"""Run Gemini Decision 2 on the archived English VisVerify-Bench split."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
import os
from pathlib import Path

from PIL import Image
import requests

from benchmarks.live_cascade import Journal, MANIFEST_SHA256, ROOT, WORKERS, benchmark_samples, read_journal
from benchmarks.visverify import load_benchmark_env, read_json, read_sample_image, write_json
from boxcheck import providers
from boxcheck.coco_audit import HARD_LIMITS, INPUT_RESERVE, RUN_CAP, run_lock

REFERENCE = ROOT / "results/box-checks"
MODEL = "gemini-decision-2"
STAGE = "gemini"
BASE_THRESHOLD = 0.80
FLAG_GRID = tuple(value / 100 for value in range(5, 101, 5))
PRICING_URL = "https://aistudio.google.com/docs/pricing#gemini-decision-2"


def complete(result):
    return result.get("scores", {}).keys() == providers.BOX_QUESTIONS.keys()


def comparison_inputs(baseline_dir=REFERENCE):
    manifest = REFERENCE / "manifest.json"
    raw, smoke, test = benchmark_samples(manifest)
    dev = [row for row in read_json(manifest)["samples"] if row["split"] == "dev"]
    if {row["photo_key"] for row in dev} & {row["photo_key"] for row in test}:
        raise ValueError("Development and test photos overlap.")
    baseline_protocol = read_json(baseline_dir / "protocol.json")
    if (baseline_protocol["models"][STAGE] != "gemini-decision-1"
            or baseline_protocol["questions"] != providers.BOX_QUESTIONS
            or (baseline_dir / "manifest.json").read_bytes().replace(b"\r\n", b"\n") != raw):
        raise ValueError("The archived Decision 1 run used a different protocol.")
    baseline = read_journal(baseline_dir / "requests.jsonl")
    if any(not complete(baseline.get((row["id"], STAGE), {})) for row in test):
        raise ValueError("The Decision 1 archive is missing test scores.")
    reference = read_journal(REFERENCE / "requests.jsonl")
    terra = {row["id"]: reference[row["id"], "terra"] for row in test}
    if any(row.get("checks", {}).keys() != providers.BOX_QUESTIONS.keys() for row in terra.values()):
        raise ValueError("The Terra archive is missing test verdicts.")
    return raw, smoke, dev, test, terra, baseline


def run(directory, cache, baseline_dir=REFERENCE):
    if providers.GEMINI_MODEL != MODEL:
        raise ValueError(f"This experiment requires {MODEL}.")
    raw, smoke, dev, test, _, _ = comparison_inputs(baseline_dir)
    samples = dev + test
    estimate = len(samples) * INPUT_RESERVE * providers.USD_PER_TOKEN
    ceiling = len(samples) * HARD_LIMITS[STAGE]
    if ceiling > RUN_CAP:
        raise ValueError("The whole-run context ceiling exceeds the $10 limit.")
    print(f"Preflight: {len(samples)} requests, zero retries, USD {estimate:.6f} estimated, "
          f"USD {ceiling:.6f} context ceiling.", flush=True)
    cache.mkdir(parents=True, exist_ok=True)
    packed = {}
    for sample in samples:
        data = read_sample_image(sample, cache)
        with Image.open(BytesIO(data)) as image:
            if max(image.size) > providers.IMAGE_DIMENSION_LIMIT:
                raise ValueError(f"Image exceeds the budgeted dimensions for {sample['id']}.")
        if len(providers.class_context(sample).encode("utf-8")) > 1024:
            raise ValueError(f"Class context exceeds the budgeted length for {sample['id']}.")
        packed[sample["id"]] = data

    load_benchmark_env()
    key = os.getenv("GEMINI_API_KEY")
    if not key:
        raise ValueError("Set GEMINI_API_KEY in the environment or project .env.")
    protocol = {
        "manifest_sha256": MANIFEST_SHA256,
        "models": {STAGE: MODEL},
        "questions": providers.BOX_QUESTIONS,
        "development_boxes": len(dev), "test_boxes": len(test),
        "flag_threshold": BASE_THRESHOLD, "flag_grid": list(FLAG_GRID),
        "development_rules": {
            "balanced_errors": "minimize total mistakes, then false alarms, then distance to 0.80, then prefer higher cutoff",
            "guarded_flags": "maximize true flags within the 0.80 false-alarm count, then minimize false alarms, "
                             "then prefer the cutoff closest to 0.80, then the higher cutoff",
        },
        "decision_1_reference": baseline_dir.name,
        "terra_reference": REFERENCE.name,
        "automatic_retries": 0,
        "input_tokens_reserved_per_request": INPUT_RESERVE,
        "max_context_tokens_per_request": providers.GEMINI_CONTEXT_LIMIT,
        "input_usd_per_million": providers.USD_PER_TOKEN * 1_000_000,
        "output_usd_per_million": 0,
        "estimated_usd": estimate, "context_ceiling_usd": ceiling, "pricing": PRICING_URL,
    }
    directory.mkdir(parents=True, exist_ok=True)
    with run_lock(directory):
        protocol_path = directory / "protocol.json"
        if protocol_path.exists() and read_json(protocol_path) != protocol:
            raise ValueError("The recorded protocol has changed. Use a new output directory.")
        write_json(protocol_path, protocol)
        (directory / "manifest.json").write_bytes(raw)
        journal = Journal(directory / "requests.jsonl")

        def work(sample):
            with requests.Session() as session:
                journal.call(sample["id"], STAGE, lambda: providers.request_stage(
                    session, key, STAGE, sample, packed[sample["id"]],
                ))

        for label, split in (("smoke", smoke), ("development", dev), ("test", test)):
            pending = [row for row in split if (row["id"], STAGE) not in journal.outcomes]
            with ThreadPoolExecutor(max_workers=WORKERS) as pool:
                for count, _ in enumerate(pool.map(work, pending), 1):
                    if count % 32 == 0 or count == len(pending):
                        print(f"{label}: {count}/{len(pending)} new boxes processed.", flush=True)
            if any(not complete(journal.outcomes[row["id"], STAGE]) for row in split):
                raise ValueError(f"Incomplete {label} scores. Inspect the request journal.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cache", type=Path, default=ROOT / ".cache")
    parser.add_argument("--baseline", type=Path, default=REFERENCE, help="Decision 1 archive directory.")
    args = parser.parse_args()
    run(args.output, args.cache, args.baseline)


if __name__ == "__main__":
    main()
