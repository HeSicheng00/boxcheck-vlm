"""Replay Gemini and Luna review decisions against saved Terra verdicts."""

import argparse
from collections import Counter
from pathlib import Path

from benchmarks.summarize import disposition, ratio, score
from benchmarks.terra import MODEL as TERRA_MODEL, list_price
from benchmarks.visverify import MODEL, OPENAI_MODEL, USD_PER_TOKEN, openai_input_cost, read_json, read_results, write_json


def gemini_cost(usage):
    tokens = usage.get("total_input_tokens")
    return tokens * USD_PER_TOKEN if type(tokens) is int and tokens >= 0 else None


def projected_cost(costs):
    return {"known_list_price_usd": sum(cost for cost in costs if cost is not None),
            "requests_with_unknown_cost": costs.count(None)}


def final_verdict(sample, terra, first_stage=None, pass_threshold=0.0):
    stage = "standalone" if first_stage is None else disposition(score(first_stage, "criteria"), pass_threshold)
    if stage in {"standalone", "review"}:
        terra_defect = terra.get("defect")
        verdict = ("defect" if terra_defect else "pass") if type(terra_defect) is bool else "unresolved"
    elif stage in {"pass", "defect"}:
        verdict = stage
    else:
        verdict = "unresolved"
    return {
        "id": sample["id"], "expected_defect": sample["expected_defect"],
        "family": sample["family"], "error_type": sample["error_type"],
        "first_stage": stage, "terra_called": stage in {"standalone", "review"}, "verdict": verdict,
    }


def metrics(rows):
    counts = Counter((row["expected_defect"], row["verdict"]) for row in rows)
    true_defect, true_pass, false_defect, false_pass, unresolved_defect, unresolved_pass = (
        counts[key] for key in ((True, "defect"), (False, "pass"), (False, "defect"), (True, "pass"),
                                (True, "unresolved"), (False, "unresolved"))
    )
    return {
        "planned": len(rows), "defects": true_defect + false_pass + unresolved_defect,
        "clean": true_pass + false_defect + unresolved_pass, "correct": true_defect + true_pass,
        "defects_found": true_defect, "defects_passed": false_pass, "clean_flagged": false_defect,
        "unresolved": unresolved_defect + unresolved_pass,
    }


def same_results(path, manifest, expected_model):
    if read_json(path / "manifest.json") != manifest:
        raise ValueError(f"Sample manifest differs in {path.name}.")
    if read_json(path / "protocol.json")["model"] != expected_model:
        raise ValueError(f"Unexpected model in {path.name}.")
    results = read_results(path / "test.jsonl")
    if results.keys() != {row["id"] for row in manifest["samples"] if row["split"] == "test"}:
        raise ValueError(f"Missing or unexpected test IDs in {path.name}.")
    return results


def replay(terra_dir, gemini_dir, luna_dir):
    manifest = read_json(terra_dir / "manifest.json")
    samples = [row for row in manifest["samples"] if row["split"] == "test"]
    terra = same_results(terra_dir, manifest, TERRA_MODEL)
    terra_prices = {identifier: list_price(row.get("usage", {})) for identifier, row in terra.items()}
    baseline = [final_verdict(sample, terra[sample["id"]]) for sample in samples]
    base_by_id = {row["id"]: row for row in baseline}
    schemes = {"terra": (baseline, [], None)}
    for name, path, model, price in (
        ("gemini", gemini_dir, MODEL, gemini_cost), ("luna", luna_dir, OPENAI_MODEL, openai_input_cost),
    ):
        decisions = same_results(path, manifest, model)
        config = read_json(path / "thresholds.json")
        if config["defect_threshold"] != 0.8:
            raise ValueError(f"Unexpected defect threshold in {path.name}.")
        threshold = config["pass_threshold"]
        rows = [final_verdict(sample, terra[sample["id"]], decisions[sample["id"]], threshold) for sample in samples]
        costs = [price(row.get("usage", {})) for row in decisions.values()]
        schemes[name] = (rows, costs, threshold)

    results = {}
    for name, (rows, decision_costs, threshold) in schemes.items():
        terra_calls = [row["id"] for row in rows if row["terra_called"]]
        costs = decision_costs + [terra_prices[identifier] for identifier in terra_calls]
        results[name] = {
            "metrics": metrics(rows), "decision_calls": len(decision_costs), "terra_calls": len(terra_calls),
            "pass_threshold": threshold, "cost": projected_cost(costs),
            "reported_terra_tokens": {
                field: sum(terra[identifier].get("usage", {}).get(field, 0) for identifier in terra_calls)
                for field in ("input_tokens", "output_tokens")
            },
            "by_family": {
                family: metrics([row for row in rows if row["family"] == family])
                for family in sorted({row["family"] for row in rows})
            },
            "changed_vs_terra": [row["id"] for row in rows if row["verdict"] != base_by_id[row["id"]]["verdict"]],
            "verdicts": rows,
        }
    return results


def write_report(path, results):
    labels = {"terra": "Terra only", "gemini": "Gemini Decision 1 → Terra", "luna": "GPT-6 Luna → Terra"}
    lines = [
        "# Terra-only audit and Decisions cascade", "",
        "Terra audited the same 96 marked VisVerify-Bench crops through the Responses API. Its single binary question "
        "used the existing criteria prompt and low reasoning effort. Each cascade replays the saved criteria scores "
        "with the frozen development thresholds. Only the review band takes a Terra verdict.",
        "", "| Route | Correct / planned | Defects found | Bad boxes passed | Good boxes flagged | Position errors found | Unresolved |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name, result in results.items():
        m = result["metrics"]
        position = result["by_family"].get("geometry", {"defects_found": 0, "defects": 0})
        lines.append(f"| {labels[name]} | {ratio(m['correct'], m['planned'])} | "
                     f"{m['defects_found']}/{m['defects']} | {m['defects_passed']} | {m['clean_flagged']} | "
                     f"{position['defects_found']}/{position['defects']} | {m['unresolved']} |")
    lines.extend([
        "", "## Requests and list-price cost", "",
        "| Route | Decision calls | Terra calls | Terra calls saved | Test cost |", "| --- | ---: | ---: | ---: | ---: |",
    ])
    for name, result in results.items():
        saved = results["terra"]["terra_calls"] - result["terra_calls"]
        cost = result["cost"]
        amount = f"${cost['known_list_price_usd']:.4f}"
        if cost["requests_with_unknown_cost"]:
            amount += f" + {cost['requests_with_unknown_cost']} unpriced"
        lines.append(f"| {labels[name]} | {result['decision_calls']} | {result['terra_calls']} | {saved} | {amount} |")
    lines.extend([
        "", "The cascade costs include a first-stage call for every test image and Terra usage only on routed images. "
        "First-stage calls were recorded during the earlier paired-prompt benchmark, so their quoted cost includes both questions. "
        "The cascades are offline replays. Test costs exclude the earlier development runs.",
        "", f"The full Terra run reported {results['terra']['reported_terra_tokens']['input_tokens']:,} input tokens "
        f"and {results['terra']['reported_terra_tokens']['output_tokens']:,} output tokens, including reasoning.",
        "", "[Raw Terra results](test.jsonl) · [Protocol](protocol.json) · [Per-box cascade decisions](cascade.json)", "",
    ])
    path.write_text("\n".join(lines), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("terra", type=Path)
    parser.add_argument("gemini", type=Path)
    parser.add_argument("luna", type=Path)
    args = parser.parse_args()
    try:
        results = replay(args.terra, args.gemini, args.luna)
        write_json(args.terra / "cascade.json", results)
        write_report(args.terra / "README.md", results)
    except (ValueError, OSError) as exc:
        parser.exit(1, f"Replay stopped: {exc}\n")


if __name__ == "__main__":
    main()
