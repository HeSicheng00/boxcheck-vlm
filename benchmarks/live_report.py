"""Summarize and compare outcomes from the live cascade journal."""

import argparse
from collections import Counter
from hashlib import sha256
from math import ceil
from pathlib import Path

from benchmarks.cascade import metrics, projected_cost
from benchmarks.live_cascade import read_journal, route, stage_price
from benchmarks.summarize import ratio
from benchmarks.visverify import read_json, write_json

LABELS = {"terra": "Terra only", "luna-terra": "Luna → Terra"}


def outcome(sample, journal, mode):
    identifier = sample["id"]
    if mode == "terra":
        reason = "standalone"
        stages = ("baseline",)
    else:
        reason = route(journal[identifier, "luna"])
        stages = ("luna",) if reason == "luna_high_defect" else ("luna", "fallback")
    calls = [journal[identifier, stage] for stage in stages]
    defect = True if reason == "luna_high_defect" else calls[-1].get("defect")
    timings = [call.get("elapsed_ms") for call in calls]
    return {
        "id": identifier, "expected_defect": sample["expected_defect"], "family": sample["family"],
        "error_type": sample["error_type"], "route": reason, "stages": stages,
        "verdict": ("defect" if defect else "pass") if type(defect) is bool else "unresolved",
        "elapsed_ms": sum(timings) if all(type(value) is int for value in timings) else None,
        "stage_costs_usd": [stage_price(stage, call) for stage, call in zip(stages, calls, strict=True)],
    }


def percentile(values, proportion):
    return sorted(values)[ceil(len(values) * proportion) - 1] if values else None


def summarize(rows):
    counts = metrics(rows)
    worst_missed = sum(row["expected_defect"] and row["verdict"] != "defect" for row in rows)
    service_times = [row["elapsed_ms"] for row in rows if row["elapsed_ms"] is not None]
    stage_calls = Counter(stage for row in rows for stage in row["stages"])
    cost = projected_cost([price for row in rows for price in row["stage_costs_usd"]])
    return {
        **counts, "conservative_missed_defects": worst_missed, "stage_calls": dict(stage_calls),
        "route_counts": dict(Counter(row["route"] for row in rows)),
        "cost": cost, "known_list_price_per_1000_usd": cost["known_list_price_usd"] * 1000 / len(rows),
        "p50_ms": percentile(service_times, .50), "p95_ms": percentile(service_times, .95),
        "timed": len(service_times),
    }


def build_report(directory, mode):
    manifest_path = directory / "manifest.json"
    protocol = read_json(directory / "protocol.json")
    if sha256(manifest_path.read_bytes()).hexdigest() != protocol["manifest_sha256"]:
        raise ValueError("The sample manifest differs from the recorded protocol.")
    source = read_json(manifest_path)
    samples = [row for row in source["samples"] if row["split"] == "test"]
    journal = read_journal(directory / "requests.jsonl")
    modes = tuple(LABELS) if mode == "paired" else (mode,)
    results = {}
    for arm in modes:
        try:
            rows = [outcome(sample, journal, arm) for sample in samples]
        except KeyError as exc:
            raise ValueError(f"The {arm} run has unfinished stage {exc.args[0]}.") from exc
        results[arm] = {
            "overall": summarize(rows),
            "by_family": {
                family: summarize([row for row in rows if row["family"] == family])
                for family in sorted({row["family"] for row in rows})
            },
            "by_error_type": {
                error: summarize([row for row in rows if row["error_type"] == error])
                for error in sorted({row["error_type"] for row in rows})
            },
            "verdicts": rows,
        }
    dev_calls = [
        stage_price("luna", journal[row["id"], "luna"])
        for row in source["samples"] if row["split"] == "dev" and (row["id"], "luna") in journal
    ]
    report = {"mode": mode, "dev_calls": len(dev_calls), "dev_cost": projected_cost(dev_calls), "arms": results}
    if mode == "paired":
        base = results["terra"]
        cascade = results["luna-terra"]
        added, recovered = [], []
        for ref, trial in zip(base["verdicts"], cascade["verdicts"], strict=True):
            if ref["expected_defect"] and ref["verdict"] == "defect" and trial["verdict"] != "defect":
                added.append(ref["id"])
            if ref["expected_defect"] and trial["verdict"] == "defect" and ref["verdict"] != "defect":
                recovered.append(ref["id"])
        b, c = base["overall"], cascade["overall"]
        all_priced = not (b["cost"]["requests_with_unknown_cost"] or c["cost"]["requests_with_unknown_cost"])
        base_cost = b["cost"]["known_list_price_usd"]
        cost_change = c["cost"]["known_list_price_usd"] / base_cost - 1 if all_priced and base_cost else None
        net_missed = len(added) - len(recovered)
        report["comparison"] = {
            "additional_missed": added, "recovered": recovered, "net_missed": net_missed,
            "test_cost_change": cost_change,
            "goal_met": None if cost_change is None else cost_change < 0 and net_missed <= 0,
        }
    return report


def write_markdown(path, report):
    lines = [
        "# Live Luna → Terra evaluation", "",
        "The benchmark uses 320 new, photo-distinct VisVerify-Bench crops across eight domains. "
        "The test has equal numbers of correct and defective boxes. Luna flags a defect at `0.80` or higher. "
        "The other cascade cases go to Terra.",
        "", "| Mode | Accuracy | Defects found | Bad boxes passed | Good boxes flagged | Unresolved | Conservative misses |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name, arm in report["arms"].items():
        m = arm["overall"]
        lines.append(f"| {LABELS[name]} | {ratio(m['correct'], m['planned'])} | {m['defects_found']}/{m['defects']} | "
                     f"{m['defects_passed']} | {m['clean_flagged']} | {m['unresolved']} | {m['conservative_missed_defects']} |")
    comparison = report.get("comparison")
    if comparison:
        cost = comparison["test_cost_change"]
        cost_label = f"{cost:+.1%}" if cost is not None else "unknown"
        status = {True: "met", False: "missed", None: "could not be evaluated against"}[comparison["goal_met"]]
        lines.extend([
            "", f"The live cascade **{status}** the pilot goal of lower model cost with no increase in conservative misses. "
            f"It missed {len(comparison['additional_missed'])} defects Terra caught and recovered {len(comparison['recovered'])} "
            f"defects Terra missed. Net misses changed by {comparison['net_missed']:+d}; test cost changed by {cost_label}.",
        ])
    lines.extend([
        "", "## Calls, latency and cost", "",
        "| Mode | Luna calls | Terra calls | Test cost | Cost per 1,000 boxes | P50 | P95 | Timed boxes |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    for name, arm in report["arms"].items():
        m = arm["overall"]
        calls = m["stage_calls"]
        cost = m["cost"]
        times = [f"{value:,} ms" if value is not None else "n/a" for value in (m["p50_ms"], m["p95_ms"])]
        suffix = "+" if cost["requests_with_unknown_cost"] else ""
        lines.append(f"| {LABELS[name]} | {calls.get('luna', 0)} | {calls.get('baseline', 0) + calls.get('fallback', 0)} | "
                     f"${cost['known_list_price_usd']:.4f}{suffix} | ${m['known_list_price_per_1000_usd']:.3f}{suffix} | "
                     f"{times[0]} | {times[1]} | {m['timed']}/{m['planned']} |")
    lines.extend([
        "", "Latency sums the measured, sequential provider calls for each box, including network time. "
        "It excludes the paired arm, the benchmark scheduler's queue and local journal writes. Concurrent jobs were capped at four.",
        f"The {report['dev_calls']} development calls used to check single-question Luna cost "
        f"${report['dev_cost']['known_list_price_usd']:.4f} at list prices and are separate from the test costs.",
        "A `+` marks a cost with unreported API usage.",
        "", "## Correct verdicts by error family", "",
        "| Family | " + " | ".join(LABELS[name] for name in report["arms"]) + " |",
        "| --- | " + " | ".join("---:" for _ in report["arms"]) + " |",
    ])
    families = next(iter(report["arms"].values()))["by_family"]
    for family in families:
        values = [arm["by_family"][family] for arm in report["arms"].values()]
        lines.append(f"| {family} | " + " | ".join(ratio(item["correct"], item["planned"]) for item in values) + " |")
    lines.extend([
        "", "## Correct verdicts by benchmark error type", "",
        "| Error type | " + " | ".join(LABELS[name] for name in report["arms"]) + " |",
        "| --- | " + " | ".join("---:" for _ in report["arms"]) + " |",
    ])
    for error in next(iter(report["arms"].values()))["by_error_type"]:
        values = [arm["by_error_type"][error] for arm in report["arms"].values()]
        lines.append(f"| `{error}` | " + " | ".join(ratio(item["correct"], item["planned"]) for item in values) + " |")
    lines.extend([
        "", "[Sample manifest](manifest.json) · [Run protocol](protocol.json) · [API journal](requests.jsonl) · [Per-box votes and routes](summary.json)", "",
    ])
    path.write_text("\n".join(lines), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--mode", choices=(*LABELS, "paired"), default="paired")
    args = parser.parse_args()
    try:
        report = build_report(args.directory, args.mode)
        suffix = "" if args.mode == "paired" else f"-{args.mode}"
        write_json(args.directory / f"summary{suffix}.json", report)
        write_markdown(args.directory / ("README.md" if not suffix else f"report{suffix}.md"), report)
    except (ValueError, OSError) as exc:
        parser.exit(1, f"Report stopped: {exc}\n")


if __name__ == "__main__":
    main()
