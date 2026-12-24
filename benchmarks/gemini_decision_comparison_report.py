"""Compare paired Gemini scores and replay both models with archived Terra verdicts."""

import argparse
from math import comb
from pathlib import Path

from benchmarks.gemini_decision_comparison import MODEL, REFERENCE, STAGE, comparison_inputs, complete
from benchmarks.live_cascade import read_journal
from benchmarks.visverify import read_json, write_json
from boxcheck.coco_audit import stage_cost


def outcomes(samples, journal, threshold, terra=None):
    rows = []
    for sample in samples:
        identifier = sample["id"]
        scores = journal[identifier, STAGE]["scores"]
        direct_flag = any(check["p_defect"] >= threshold for check in scores.values())
        review = terra is not None and not direct_flag
        rows.append({
            "id": identifier, "family": sample["family"], "expected_defect": sample["expected_defect"],
            "flag": any(terra[identifier]["checks"].values()) if review else direct_flag,
            "terra_review": review,
        })
    return rows


def metrics(rows):
    false_alarms = sum(row["flag"] and not row["expected_defect"] for row in rows)
    misses = sum(not row["flag"] and row["expected_defect"] for row in rows)
    positives = sum(row["expected_defect"] for row in rows)
    return {
        "boxes": len(rows), "correct": len(rows) - false_alarms - misses,
        "false_alarms": false_alarms, "good_boxes": len(rows) - positives,
        "misses": misses, "bad_boxes": positives,
        "terra_reviews": sum(row["terra_review"] for row in rows),
    }


def pair_change(before, after):
    improved = worsened = 0
    for old, new in zip(before, after, strict=True):
        if (old["id"], old["expected_defect"]) != (new["id"], new["expected_defect"]):
            raise ValueError("Paired benchmark sample identities differ.")
        if old["flag"] != new["flag"]:
            improved += new["flag"] == new["expected_defect"]
            worsened += old["flag"] == old["expected_defect"]
    changed = improved + worsened
    p_value = min(1.0, 2 * sum(comb(changed, k) for k in range(min(improved, worsened) + 1)) / 2**changed)
    return {"improved": improved, "worsened": worsened, "mcnemar_exact_p": p_value}


def choose_cutoffs(dev, journal, grid, baseline_threshold):
    curve = {cutoff: metrics(outcomes(dev, journal, cutoff)) for cutoff in grid}
    max_false_alarms = metrics(outcomes(dev, journal, baseline_threshold))["false_alarms"]

    def tie(cutoff):
        return round(abs(cutoff - baseline_threshold), 2), -cutoff

    balanced = min(curve, key=lambda cut: (-curve[cut]["correct"], curve[cut]["false_alarms"], *tie(cut)))
    guarded = min((cut for cut in curve if curve[cut]["false_alarms"] <= max_false_alarms),
                  key=lambda cut: (curve[cut]["misses"], curve[cut]["false_alarms"], *tie(cut)))
    return {"balanced_errors": balanced, "guarded_flags": guarded}, curve


def usage(journal, samples):
    recorded = [journal[row["id"], STAGE] for row in samples if (row["id"], STAGE) in journal]
    reported = [row["usage"]["total_input_tokens"] for row in recorded]
    prices = [stage_cost(STAGE, row) for row in recorded]
    return {"requests": len(recorded), "input_tokens": sum(reported), "max_input_tokens": max(reported),
            "estimated_usd": sum(prices)}


def build_report(directory, baseline_dir=None):
    protocol = read_json(directory / "protocol.json")
    baseline_name = protocol["decision_1_reference"]
    baseline_dir = baseline_dir or REFERENCE.parent / baseline_name
    if baseline_dir.name != baseline_name:
        raise ValueError("Use the Decision 1 archive recorded in the run protocol.")
    raw, _, dev, test, terra, baseline = comparison_inputs(baseline_dir)
    journal = read_journal(directory / "requests.jsonl")
    if (protocol["models"] != {STAGE: MODEL} or
            (directory / "manifest.json").read_bytes().replace(b"\r\n", b"\n") != raw):
        raise ValueError("The Decision 2 run used a different model or manifest.")
    expected = {(row["id"], STAGE) for row in dev + test}
    if journal.keys() != expected or any(not complete(row) or row.get("model") != MODEL
                                         for row in journal.values()):
        raise ValueError("The Decision 2 run is missing scores or contains another model.")
    threshold = protocol["flag_threshold"]
    selected, dev_curve = choose_cutoffs(dev, journal, protocol["flag_grid"], threshold)
    report = {
        "usage": {"decision_1": usage(baseline, dev + test), "decision_2": usage(journal, dev + test)},
        "thresholds": {"default": threshold, **selected}, "development_curve": dev_curve,
        "development_at_default": metrics(outcomes(dev, journal, threshold)),
        "test": {}, "paired_changes": {}, "exploratory_test_curve": [],
    }
    for name, reviews in (("decision_only", None), ("terra_replay", terra)):
        old = outcomes(test, baseline, threshold, reviews)
        default = outcomes(test, journal, threshold, reviews)
        runs = {"decision_1_default": old, "decision_2_default": default}
        runs.update({policy: outcomes(test, journal, cutoff, reviews) for policy, cutoff in selected.items()})
        report["test"][name] = {
            run: {**metrics(rows), "by_family": {
                family: metrics([row for row in rows if row["family"] == family])
                for family in sorted({row["family"] for row in rows})
            }} for run, rows in runs.items()
        }
        report["paired_changes"][name] = {"decision_2_vs_1": pair_change(old, default), **{
            policy: pair_change(default, runs[policy]) for policy in selected
        }}
    for cutoff in protocol["flag_grid"]:
        report["exploratory_test_curve"].append({
            "threshold": cutoff,
            "decision_only": metrics(outcomes(test, journal, cutoff)),
            "terra_replay": metrics(outcomes(test, journal, cutoff, terra)),
        })
    return report


def write_report(directory, report):
    thresholds = report["thresholds"]
    lines = [
        "# Gemini Decision 2 on VisVerify-Bench", "",
        "Gemini Decision 2 scored 48 English development crops and the same 320 photo-disjoint test "
        "crops as Decision 1. Both models received the same image, class context, and two questions "
        "per test crop. The test set contains "
        "160 correct and 160 defective boxes. A box is flagged directly when either defect score reaches "
        "the cutoff. In the cascade replay, all remaining boxes use the same archived GPT-6.1 Terra verdicts.", "",
        "## Test results", "",
        "| Route | Model and cutoff | Correct | False alarms | Misses | Terra reviews |",
        "| --- | --- | ---: | ---: | ---: | ---: |",
    ]
    variants = {
        "decision_1_default": ("Decision 1", "default"),
        "decision_2_default": ("Decision 2", "default"),
        "balanced_errors": ("Decision 2, equal error costs", "balanced_errors"),
        "guarded_flags": ("Decision 2, guarded flags", "guarded_flags"),
    }
    if thresholds["balanced_errors"] == thresholds["guarded_flags"]:
        variants["balanced_errors"] = ("Decision 2, development-selected", "balanced_errors")
        del variants["guarded_flags"]
    for route, name in (("Decision only", "decision_only"), ("Terra replay", "terra_replay")):
        for variant, (label, policy) in variants.items():
            result = report["test"][name][variant]
            correct, total = result["correct"], result["boxes"]
            lines.append(f"| {route} | {label} at {thresholds[policy]:.2f} | "
                         f"{correct}/{total} ({correct / total:.2%}) | {result['false_alarms']} | "
                         f"{result['misses']} | {result['terra_reviews'] if name == 'terra_replay' else '—'} |")

    default = thresholds["default"]
    balanced, guarded = thresholds["balanced_errors"], thresholds["guarded_flags"]
    lines.extend([
        "", "## Threshold calibration", "",
        f"Cutoffs were selected on the 48 development boxes before scoring test outcomes offline. "
        f"Equal error costs selected `{balanced:.2f}` by minimizing false alarms plus misses. "
        f"Guarded flags selected `{guarded:.2f}` by maximizing correctly flagged defects while keeping "
        f"development false alarms at or below the count at `{default:.2f}`. "
        f"Both rules favored fewer false alarms on ties, then proximity to `{default:.2f}`, "
        "then the higher threshold. Only eight development boxes had archived Terra verdicts, so the "
        "selection rules use Decision scores and ground truth. The test threshold sweep in the JSON is exploratory.", "",
        "| Development setting | False alarms (24 good boxes) | Misses (24 defective boxes) |",
        "| --- | ---: | ---: |",
    ])
    for label, cutoff in (("Default", default), ("Equal error costs", balanced), ("Guarded flags", guarded)):
        result = report["development_curve"][cutoff]
        lines.append(f"| {label} at {cutoff:.2f} | {result['false_alarms']} | {result['misses']} |")

    lines.extend(["", "At the default cutoff, the paired changes from Decision 1 to 2 were:", ""])
    for route, name in (("Decision only", "decision_only"), ("Terra replay", "terra_replay")):
        change = report["paired_changes"][name]["decision_2_vs_1"]
        lines.append(f"- {route} corrected {change['improved']} previous errors and introduced "
                     f"{change['worsened']} new ones (two-sided exact McNemar p = {change['mcnemar_exact_p']:.3g}).")
    lines.extend(["", "### Change from the Decision 2 default", ""])
    replay = report["test"]["terra_replay"]
    for run, (label, policy) in variants.items():
        if policy == "default":
            continue
        result = replay[run]
        baseline = replay["decision_2_default"]
        change = report["paired_changes"]["terra_replay"][run]
        lines.append(f"- {label} at `{thresholds[policy]:.2f}` changed Terra reviews by "
                     f"{result['terra_reviews'] - baseline['terra_reviews']:+}, false alarms by "
                     f"{result['false_alarms'] - baseline['false_alarms']:+}, and misses by "
                     f"{result['misses'] - baseline['misses']:+} in the test replay "
                     f"(two-sided exact McNemar p = {change['mcnemar_exact_p']:.3g}).")
    older = report["usage"]["decision_1"]
    newer = report["usage"]["decision_2"]
    lines.extend([
        "", "## Cost", "",
        f"Decision 2 made {newer['requests']} requests and consumed {newer['input_tokens']:,} input tokens, "
        f"for an estimated ${newer['estimated_usd']:.6f} at standard list price. The Decision 1 archive "
        f"contains {older['requests']} requests on these samples and "
        f"{older['input_tokens']:,} input tokens (${older['estimated_usd']:.6f}). "
        "Terra verdicts were read from the archive. "
        "[Google pricing](https://aistudio.google.com/docs/pricing#gemini-decision-2)", "",
        "[Protocol](protocol.json) · [Manifest](manifest.json) · [Decision 2 journal](requests.jsonl) · "
        "[Detailed results](summary.json)", "",
    ])
    (directory / "README.md").write_text("\n".join(lines), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--baseline", type=Path, help="Override the location of the Decision 1 archive.")
    args = parser.parse_args()
    directory = args.directory
    report = build_report(directory, args.baseline)
    write_json(directory / "summary.json", report)
    write_report(directory, report)


if __name__ == "__main__":
    main()
