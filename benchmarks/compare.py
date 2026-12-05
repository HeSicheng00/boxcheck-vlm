"""Compare Gemini and OpenAI Decisions on the same VisVerify-Bench rows."""

import argparse
from pathlib import Path
from statistics import median

from benchmarks.summarize import attach_results, binary_metrics, paired_delta, ratio, score
from benchmarks.visverify import ARMS, MODEL, OPENAI_MODEL, read_json, write_json


def matched_rows(gemini, openai, arm):
    openai_by_id = {row["id"]: row for row in openai}
    matched = []
    for row in gemini:
        other = openai_by_id.get(row["id"])
        if other is None or score(row, arm) is None or score(other, arm) is None:
            continue
        if row["expected_defect"] != other["expected_defect"]:
            raise ValueError(f"Ground truth differs for {row['id']}.")
        matched.append({**row, "scores": {
            "baseline": {"p_defect": score(row, arm)},
            "criteria": {"p_defect": score(other, arm)},
        }})
    return matched


def compare_runs(gemini_dir, openai_dir):
    if read_json(gemini_dir / "manifest.json") != read_json(openai_dir / "manifest.json"):
        raise ValueError("Provider runs must use the same sample manifest.")
    gemini_protocol = read_json(gemini_dir / "protocol.json")
    openai_protocol = read_json(openai_dir / "protocol.json")
    if (gemini_protocol["model"], openai_protocol["model"]) != (MODEL, OPENAI_MODEL):
        raise ValueError("Expected Gemini Decision 1 followed by OpenAI GPT-6 Luna.")
    sources = {"gemini": gemini_dir, "openai": openai_dir}
    rows = {name: attach_results(directory, "test") for name, directory in sources.items()}
    summaries = {name: read_json(directory / "summary.json") for name, directory in sources.items()}
    comparisons = {}
    for arm in ARMS:
        paired = matched_rows(rows["gemini"], rows["openai"], arm)
        by_provider = {}
        for name, side in (("gemini", "baseline"), ("openai", "criteria")):
            summary = summaries[name]
            tested = summary["splits"]["test"]
            by_provider[name] = {
                "binary": binary_metrics(paired, side),
                "by_family": {
                    family: binary_metrics([row for row in paired if row["family"] == family], side)
                    for family in sorted({row["family"] for row in paired})
                },
                "routing": tested["variants"][arm]["routing"],
                "bad_pass": tested["variants"][arm]["bad_pass"],
                "good_defect": tested["variants"][arm]["good_defect"],
                "pass_threshold": summary["thresholds"]["pass_threshold"],
                "defect_threshold": summary["thresholds"]["defect_threshold"],
                "attempted": tested["attempted"],
            }
        comparisons[arm] = {"paired": len(paired), "delta": paired_delta(paired), "providers": by_provider}
    return {
        "planned": len(rows["gemini"]), "arms": comparisons,
        "usage": {
            name: {
                **summaries[name]["cost"],
                "requests": sum(s["attempted"] for s in summaries[name]["splits"].values()),
                "test_median_latency_ms": median([row["elapsed_ms"] for row in test if "elapsed_ms" in row])
                if any("elapsed_ms" in row for row in test) else None,
            }
            for name, test in rows.items()
        },
    }


def write_comparison(path, comparison):
    lines = [
        "# Gemini Decision 1 vs. GPT-6 Luna", "",
        "Both native Decisions endpoints received the same cropped images and class definitions. "
        "OpenAI receives the original Gemini rubric wording in its predicate instructions.",
        "", "## Matched test results at the 0.50 defect threshold", "",
        "| Prompt | Provider | Accuracy | Defect recall | False alarms | Box position errors found |",
        "| --- | --- | ---: | ---: | ---: | ---: |",
    ]
    for arm, data in comparison["arms"].items():
        for provider, result in data["providers"].items():
            binary = result["binary"]
            geometry = result["by_family"].get("geometry", {"correct": 0, "total": 0})
            lines.append(
                f"| {arm} | {provider} | {ratio(binary['correct'], binary['total'])} | "
                f"{ratio(binary['true_positive'], binary['true_positive'] + binary['false_negative'])} | "
                f"{ratio(binary['false_positive'], binary['false_positive'] + binary['true_negative'])} | "
                f"{ratio(geometry['correct'], geometry['total'])} |"
            )
    for arm, data in comparison["arms"].items():
        delta = data["delta"]
        if delta["ci95"] is not None:
            lower, upper = delta["ci95"]
            lines.extend(["", f"For the **{arm}** prompt, Luna minus Gemini was "
                          f"**{100 * delta['accuracy_delta']:+.1f} percentage points** "
                          f"(paired 95% bootstrap CI {100 * lower:+.1f} to {100 * upper:+.1f}, "
                          f"{data['paired']}/{comparison['planned']} matched samples)."])
    lines.extend([
        "", "## Test routing at each model's dev threshold", "",
        "| Prompt | Provider | Pass threshold | Good boxes passed | Bad boxes passed | Good boxes flagged | Needs review | Failed |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    for arm, data in comparison["arms"].items():
        for provider, result in data["providers"].items():
            route = result["routing"]
            lines.append(
                f"| {arm} | {provider} | {result['pass_threshold']:.2f} | "
                f"{route.get('pass', 0) - result['bad_pass']} | {result['bad_pass']} | {result['good_defect']} | "
                f"{ratio(route.get('review', 0), result['attempted'])} | {route.get('failed', 0)} |"
            )
    lines.extend([
        "", "Both models use a `0.80` automatic defect threshold. A pass threshold of `0.00` disables auto-pass.",
        "", "## Usage for both splits", "", "| Provider | Requests | Reported input tokens | List-price cost | Median test latency |",
        "| --- | ---: | ---: | ---: | ---: |",
    ])
    for provider, usage in comparison["usage"].items():
        latency = usage["test_median_latency_ms"]
        latency_label = f"{latency:,.0f} ms" if latency is not None else "n/a"
        lines.append(f"| {provider} | {usage['requests']} | {usage['known_input_tokens']:,} | "
                     f"${usage['known_usage_list_price_usd']:.4f} | {latency_label} |")
    for provider, usage in comparison["usage"].items():
        if usage["usage_unreported_requests"]:
            lines.extend(["", f"{provider} had {usage['usage_unreported_requests']} requests with unreported usage."])
    lines.extend([
        "", "Latency includes client and network time from separate runs. The balanced pilot is small and does not estimate production error prevalence.",
        "", "[Luna run](README.md) · [Gemini run](../decision1-prompt-pilot/README.md) · [Reproduction](../../README.md)", "",
    ])
    path.write_text("\n".join(lines), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("gemini", type=Path)
    parser.add_argument("openai", type=Path)
    args = parser.parse_args()
    result = compare_runs(args.gemini, args.openai)
    write_json(args.openai / "comparison.json", result)
    write_comparison(args.openai / "comparison.md", result)


if __name__ == "__main__":
    main()
