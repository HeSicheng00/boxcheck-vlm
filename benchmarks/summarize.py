"""Freeze review thresholds on dev and report the paired test results."""

import argparse
from collections import Counter
from pathlib import Path
import random

from benchmarks.visverify import (
    ARMS, INPUT_LIMIT, OPENAI_CONTEXT_LIMIT, OPENAI_MODEL, SEED, USD_PER_TOKEN, openai_input_cost,
    read_json, read_results, write_json,
)

DEFECT_THRESHOLD = 0.8
PASS_CANDIDATES = (0.1, 0.2, 0.3)


def score(row, arm):
    return row.get("scores", {}).get(arm, {}).get("p_defect")


def disposition(probability, pass_threshold):
    if probability is None:
        return "failed"
    if probability >= DEFECT_THRESHOLD:
        return "defect"
    if pass_threshold > 0 and probability <= pass_threshold:
        return "pass"
    return "review"


def attach_results(directory, split):
    manifest = read_json(directory / "manifest.json")
    results = read_results(directory / f"{split}.jsonl")
    return [
        {**sample, **results.get(sample["id"], {})}
        for sample in manifest["samples"] if sample["split"] == split
    ]


def has_paired_scores(row):
    return all(score(row, arm) is not None for arm in ARMS)


def freeze(directory):
    destination = directory / "thresholds.json"
    if destination.exists():
        raise ValueError("Thresholds are already frozen.")
    dev = attach_results(directory, "dev")
    if not dev or any("elapsed_ms" not in row for row in dev):
        raise ValueError("Every developer sample must be attempted before freezing thresholds.")
    bad = [row for row in dev if row["expected_defect"]]
    fully_scored = bool(bad) and all(has_paired_scores(row) for row in bad)
    passing = [
        candidate for candidate in PASS_CANDIDATES if fully_scored
        and all(score(row, arm) > candidate for row in bad for arm in ARMS)
    ]
    write_json(destination, {
        "pass_threshold": max(passing, default=0.0), "defect_threshold": DEFECT_THRESHOLD,
        "dev_rows": len(dev), "dev_pairs": sum(has_paired_scores(row) for row in dev),
        "pass_candidates": list(PASS_CANDIDATES),
    })


def binary_metrics(rows, arm):
    counts = Counter((row["expected_defect"], score(row, arm) >= 0.5) for row in rows)
    tp, tn, fp, fn = (counts[key] for key in ((True, True), (False, False), (False, True), (True, False)))
    return {
        "correct": tp + tn, "total": len(rows), "true_positive": tp, "true_negative": tn,
        "false_positive": fp, "false_negative": fn,
    }


def paired_delta(rows):
    differences = []
    improvements, regressions = [], []
    for row in rows:
        expected = row["expected_defect"]
        base_ok = (score(row, "baseline") >= 0.5) == expected
        criteria_ok = (score(row, "criteria") >= 0.5) == expected
        delta = int(criteria_ok) - int(base_ok)
        differences.append(delta)
        if delta == 1:
            improvements.append(row["id"])
        elif delta == -1:
            regressions.append(row["id"])
    if not differences:
        return {"accuracy_delta": None, "ci95": None, "improvements": [], "regressions": []}
    rng = random.Random(SEED)
    # Stratified paired bootstrap keeps the pilot's deliberately fixed class mix.
    strata = {
        family: [delta for row, delta in zip(rows, differences, strict=True) if row["family"] == family]
        for family in {row["family"] for row in rows}
    }
    strata = [strata[family] for family in sorted(strata)]
    n = len(differences)
    estimates = sorted(
        sum(sum(rng.choices(group, k=len(group))) for group in strata) / n for _ in range(10_000)
    )
    return {
        "accuracy_delta": sum(differences) / n, "ci95": [estimates[250], estimates[9749]],
        "improvements": improvements, "regressions": regressions,
    }


def summarize_split(rows, pass_threshold, usage_field="total_input_tokens"):
    paired = [row for row in rows if has_paired_scores(row)]
    attempted = [row for row in rows if "elapsed_ms" in row]
    reported_usage = [row.get("usage", {}).get(usage_field) for row in attempted]
    known_tokens = [tokens for tokens in reported_usage if type(tokens) is int and tokens >= 0]
    output = {
        "planned": len(rows), "attempted": len(attempted), "paired": len(paired),
        "requests_without_full_pair": len(attempted) - len(paired),
        "known_input_tokens": sum(known_tokens), "requests_without_usage": len(attempted) - len(known_tokens),
        "paired_difference": paired_delta(paired), "variants": {},
    }
    for arm in ARMS:
        states = [(row, disposition(score(row, arm), pass_threshold)) for row in attempted]
        output["variants"][arm] = {
            "binary": binary_metrics(paired, arm),
            "by_error_type": {
                error: binary_metrics([row for row in paired if row["error_type"] == error], arm)
                for error in sorted({row["error_type"] for row in paired})
            },
            "routing": dict(Counter(state for _, state in states)),
            "bad_pass": sum(state == "pass" and row["expected_defect"] for row, state in states),
            "good_defect": sum(state == "defect" and not row["expected_defect"] for row, state in states),
        }
    return output


def make_summary(directory):
    thresholds = read_json(directory / "thresholds.json")
    model = read_json(directory / "protocol.json")["model"]
    openai = model == OPENAI_MODEL
    rows = {split: attach_results(directory, split) for split in ("dev", "test")}
    by_split = {
        split: summarize_split(samples, thresholds["pass_threshold"], "input_tokens" if openai else "total_input_tokens")
        for split, samples in rows.items()
    }
    known = sum(split["known_input_tokens"] for split in by_split.values())
    missing = sum(split["requests_without_usage"] for split in by_split.values())
    known_cost = known * USD_PER_TOKEN
    unreported_ceiling = INPUT_LIMIT * USD_PER_TOKEN
    if openai:
        prices = [
            openai_input_cost(row.get("usage", {}))
            for samples in rows.values() for row in samples if "elapsed_ms" in row
        ]
        known_cost = sum(price for price in prices if price is not None)
        missing = prices.count(None)
        unreported_ceiling = OPENAI_CONTEXT_LIMIT * USD_PER_TOKEN * 2
    cost = {
        "standard_input_usd_per_million": 0.10, "known_input_tokens": known,
        "known_usage_list_price_usd": known_cost,
        "usage_unreported_requests": missing,
        "upper_bound_including_unreported_usd": known_cost + missing * unreported_ceiling,
    }
    summary = {"model": model, "thresholds": thresholds, "splits": by_split, "cost": cost}
    write_json(directory / "summary.json", summary)
    return summary


def ratio(numerator, denominator):
    return f"{numerator}/{denominator} ({numerator / denominator:.1%})" if denominator else "n/a"


def write_report(directory, summary):
    test = summary["splits"]["test"]
    dev = summary["splits"]["dev"]
    variants = test["variants"]
    difference = test["paired_difference"]
    thresholds = summary["thresholds"]
    cost = summary["cost"]
    lines = [
        f"# {summary['model']} on VisVerify-Bench", "",
        f"Paired detection pilot with {dev['paired']}/{dev['planned']} dev pairs and {test['paired']}/{test['planned']} test pairs.",
        "Both questions shared the same crop and class definition in one Decisions API request per sample.",
        "The test sample is balanced by design. Its error rate does not estimate error prevalence in a production dataset.",
        "", "## Held-out results at a 0.50 defect threshold", "",
        "| Prompt | Accuracy | Defect recall | False alarms on correct boxes |", "| --- | ---: | ---: | ---: |",
    ]
    for arm, variant in variants.items():
        b = variant["binary"]
        lines.append(
            f"| {arm} | {ratio(b['correct'], b['total'])} | "
            f"{ratio(b['true_positive'], b['true_positive'] + b['false_negative'])} | "
            f"{ratio(b['false_positive'], b['false_positive'] + b['true_negative'])} |"
        )
    if difference["ci95"] is not None:
        lower, upper = difference["ci95"]
        lines.extend([
            "", f"The criteria prompt changed accuracy by **{difference['accuracy_delta'] * 100:+.1f} percentage points** "
            f"(paired stratified bootstrap 95% CI {lower * 100:+.1f} to {upper * 100:+.1f}). "
            f"It corrected {len(difference['improvements'])} baseline decisions and reversed "
            f"{len(difference['regressions'])} correct baseline decisions.",
        ])
        if lower <= 0 <= upper:
            lines.append("The interval includes zero, so this pilot does not establish an accuracy improvement.")
    lines.extend(["", "## Accuracy by benchmark label", "", "| Benchmark label | Baseline | Criteria |", "| --- | ---: | ---: |"])
    for error, baseline in variants["baseline"]["by_error_type"].items():
        criteria = variants["criteria"]["by_error_type"][error]
        lines.append(f"| `{error}` | {ratio(baseline['correct'], baseline['total'])} | {ratio(criteria['correct'], criteria['total'])} |")
    lines.extend([
        "", "## Review routing", "",
        f"The common pass threshold from dev was `{thresholds['pass_threshold']:.2f}`. The defect threshold was `{DEFECT_THRESHOLD:.2f}`.",
        "", "| Prompt | Auto-pass | Auto-flag | Bad boxes passed | Good boxes flagged | Needs review | Failed |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    for arm, variant in variants.items():
        route = variant["routing"]
        lines.append(
            f"| {arm} | {ratio(route.get('pass', 0), test['attempted'])} | {ratio(route.get('defect', 0), test['attempted'])} | "
            f"{variant['bad_pass']} | {variant['good_defect']} | {ratio(route.get('review', 0), test['attempted'])} | "
            f"{route.get('failed', 0)} |"
        )
    lines.extend([
        "", "## Requests and cost", "",
        f"{dev['attempted'] + test['attempted']} requests were attempted; "
        f"{dev['requests_without_full_pair'] + test['requests_without_full_pair']} returned at least one unusable answer. "
        f"The API reported {cost['known_input_tokens']:,} input tokens, equivalent to "
        f"**${cost['known_usage_list_price_usd']:.4f}** at standard list price. "
        f"{cost['usage_unreported_requests']} attempted requests lacked usage metadata.",
        "", "The [manifest](manifest.json) records the sample IDs and image hashes. "
        "The [protocol](protocol.json) contains both verbatim prompts. "
        "Raw outcomes are in [dev.jsonl](dev.jsonl) and [test.jsonl](test.jsonl).", "",
    ])
    (directory / "README.md").write_text("\n".join(lines), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("command", choices=("freeze", "report"))
    args = parser.parse_args()
    if args.command == "freeze":
        freeze(args.directory)
    else:
        summary = make_summary(args.directory)
        write_report(args.directory, summary)


if __name__ == "__main__":
    main()
