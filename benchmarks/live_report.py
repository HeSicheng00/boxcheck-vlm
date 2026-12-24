"""Report measured provider usage and replayed routes on held-out boxes."""

import argparse
from collections import Counter
from math import ceil
from pathlib import Path

from benchmarks.live_cascade import benchmark_samples, read_journal
from benchmarks.visverify import read_json, write_json
from boxcheck.coco_audit import DECISION_STAGES, MODEL_IDS, case_result, stage_cost


def cost(prices):
    return {"known_usd": sum(price for price in prices if price is not None), "unpriced": prices.count(None)}


def summarize(rows):
    counts = Counter((row["expected_defect"], row["status"]) for row in rows)
    times = sorted(row["elapsed_ms"] for row in rows if row["elapsed_ms"] is not None)
    return {
        "boxes": len(rows),
        "correct": counts[True, "defect"] + counts[False, "pass"],
        "missed_defects": sum(count for (bad, verdict), count in counts.items() if bad and verdict != "defect"),
        "false_alarms": counts[False, "defect"],
        "unresolved": counts[True, "unresolved"] + counts[False, "unresolved"],
        "terra_calls": sum("terra" in row["stages"] for row in rows),
        "direct_flags": sum(row["route"] == "decision_flag" for row in rows),
        "cost": cost([price for row in rows for price in row["stage_costs"].values()]),
        "timed_boxes": len(times), "p95_ms": times[ceil(.95 * len(times)) - 1] if times else None,
    }


def route_rows(samples, journal, mode, *, models=MODEL_IDS):
    rows = []
    for sample in samples:
        identifier = sample["id"]
        called = {}

        def request(stage):
            called[stage] = journal[identifier, stage]
            return called[stage]

        result = case_result(mode, request, models=models)
        timings = [call.get("elapsed_ms") for call in called.values()]
        rows.append({
            "id": identifier, "expected_defect": sample["expected_defect"], "family": sample["family"],
            "error_type": sample["error_type"], **result, "stages": list(called),
            "stage_costs": {stage: stage_cost(stage, response) for stage, response in called.items()},
            "elapsed_ms": sum(timings) if all(type(value) is int for value in timings) else None,
        })
    return rows


def build_report(directory):
    _, dev, test = benchmark_samples(directory / "manifest.json")
    protocol = read_json(directory / "protocol.json")
    journal = read_journal(directory / "requests.jsonl")
    if any((row["id"], stage) not in journal for row in dev + test for stage in MODEL_IDS):
        raise ValueError("The benchmark has unattempted samples.")
    result = {
        "manifest_sha256": protocol["manifest_sha256"],
        "models": protocol["models"],
        "dev_cost": cost([stage_cost(stage, journal[row["id"], stage]) for row in dev for stage in MODEL_IDS]),
        "measured_test_cost": cost([stage_cost(stage, journal[row["id"], stage]) for row in test for stage in MODEL_IDS]),
        "routes": {},
    }
    for mode in ("terra", *DECISION_STAGES):
        rows = route_rows(test, journal, mode, models=protocol["models"])
        result["routes"][mode] = {"overall": summarize(rows), "boxes": rows}
    return result


def as_usd(amount):
    return f"${amount['known_usd']:.4f}" + ("+" if amount["unpriced"] else "")


def write_report(directory, report):
    gemini = report["models"]["gemini"].replace("gemini-decision-", "Gemini Decision ")
    labels = {"terra": "Terra", "luna-terra": "Luna → Terra", "gemini-terra": f"{gemini} → Terra"}
    lines = [
        "# Identity and box fit on VisVerify-Bench", "",
        f"Luna, {gemini} and Terra each checked the same 320 held-out crops. "
        "The 160 defective boxes include class swaps, geometry errors, wrong targets and mixed errors. "
        "Each cascade directly flags a box when either Decision defect score reaches `0.80`. "
        "Terra's measured verdict and usage are shared across the routing replays.", "",
        "| Route | Accuracy | Missed defects | Good boxes flagged | Unresolved | Terra calls | Model cost |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for mode, result in report["routes"].items():
        m = result["overall"]
        label = labels[mode] + (" (replay)" if mode in DECISION_STAGES else "")
        lines.append(f"| {label} | {m['correct']}/{m['boxes']} ({m['correct']/m['boxes']:.1%}) | "
                     f"{m['missed_defects']} | {m['false_alarms']} | {m['unresolved']} | "
                     f"{m['terra_calls']} | {as_usd(m['cost'])} |")
    lines.extend([
        "", "Unresolved defective boxes count as misses. Each cascade includes 320 Decision calls. "
        "Costs use reported tokens and standard USD list prices. A plus sign indicates unknown usage. "
        "Replay counts and costs describe routing on this sample.", "",
        f"Measured cost for all three providers was {as_usd(report['measured_test_cost'])} on the test set "
        f"and {as_usd(report['dev_cost'])} on the eight developer samples.", "",
        "## Correct verdicts by benchmark error type", "",
        "| Error type | " + " | ".join(labels.values()) + " |",
        "| --- | ---: | ---: | ---: |",
    ])
    routes = report["routes"]
    for name in sorted({row["error_type"] for row in routes["terra"]["boxes"]}):
        grouped = [summarize([row for row in route["boxes"] if row["error_type"] == name])
                   for route in routes.values()]
        lines.append(f"| `{name}` | " + " | ".join(f"{g['correct']}/{g['boxes']}" for g in grouped) + " |")
    lines.extend(["", "[Sample manifest](manifest.json) · [Protocol](protocol.json) · "
                  "[Per-box outcomes](summary.json) · [Provider journal](requests.jsonl)", ""])
    (directory / "README.md").write_text("\n".join(lines), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    try:
        report = build_report(args.directory)
        write_json(args.directory / "summary.json", report)
        write_report(args.directory, report)
    except (ValueError, OSError) as exc:
        parser.exit(1, f"Report stopped: {exc}\n")


if __name__ == "__main__":
    main()
