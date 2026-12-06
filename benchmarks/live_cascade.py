"""Measure the two box checks and replay both cascades on a fixed benchmark."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from io import BytesIO
import json
import os
from pathlib import Path
from threading import Event, Lock

from PIL import Image
import requests

from benchmarks.visverify import load_benchmark_env, read_json, read_sample_image, write_json
from boxcheck import providers
from boxcheck.coco_audit import FATAL, HARD_LIMITS, INPUT_RESERVE, MODEL_IDS, RUN_CAP, STAGE_ESTIMATES, input_tokens, run_lock, stage_cost

ROOT = Path(__file__).resolve().parent
DEFAULT_MANIFEST = ROOT / "results/live-cascade/manifest.json"
MANIFEST_SHA256 = "832b483f78f73f9d3727a305dddea304ed1e4fb074d0b788f2b307db471267e9"
WORKERS = 4


class RunStopped(RuntimeError):
    pass


def read_journal(path):
    outcomes = {}
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            event = json.loads(line)
            key = event["id"], event["stage"]
            if event["event"] == "started":
                if key in outcomes:
                    raise ValueError(f"Duplicate model attempt for {key}.")
                outcomes[key] = {"error": "interrupted", "request_error": "interrupted"}
            elif event["event"] == "finished" and key in outcomes and outcomes[key].get("error") == "interrupted":
                outcomes[key] = event["result"]
            else:
                raise ValueError(f"Invalid journal entry for {key}.")
    return outcomes


class Journal:
    def __init__(self, path):
        self.path = path
        self.outcomes = read_journal(path)
        self.lock = Lock()
        self.stop = Event()
        self.reserved = 0.0
        for (_, stage), row in self.outcomes.items():
            price = stage_cost(stage, row)
            self.reserved += HARD_LIMITS[stage] if price is None else price

    def append(self, event):
        with self.path.open("a", encoding="utf-8") as output:
            output.write(json.dumps(event) + "\n")
            output.flush()
            os.fsync(output.fileno())

    def call(self, identifier, stage, send):
        key = identifier, stage
        ceiling = HARD_LIMITS[stage]
        with self.lock:
            if self.stop.is_set():
                raise RunStopped("The run is paused.")
            if key in self.outcomes:
                return self.outcomes[key]
            if self.reserved + ceiling > RUN_CAP:
                self.stop.set()
                raise RunStopped("Another request could exceed the run's $10 budget.")
            self.append({"event": "started", "id": identifier, "stage": stage})
            self.reserved += ceiling
        result = send()
        with self.lock:
            self.append({"event": "finished", "id": identifier, "stage": stage, "result": result})
            self.outcomes[key] = result
            price = stage_cost(stage, result)
            if price is not None:
                self.reserved += price - ceiling
            tokens = input_tokens(stage, result)
            if result.get("error") in FATAL or (type(tokens) is int and tokens > INPUT_RESERVE):
                self.stop.set()
                raise RunStopped(f"Check the recorded API error or usage for {identifier}/{stage} before continuing.")
        return result


def benchmark_samples(path):
    raw = path.read_bytes().replace(b"\r\n", b"\n")
    if sha256(raw).hexdigest() != MANIFEST_SHA256:
        raise ValueError("The evaluation requires the published VisVerify-Bench manifest.")
    samples = json.loads(raw)["samples"]
    dev = [row for row in samples if row["split"] == "dev"]
    smoke = [row for row in dev if row["family"] == "correct"][:4]
    smoke.extend(next(row for row in dev if row["family"] == family)
                 for family in ("class_swap", "geometry", "wrong_target", "mixed"))
    test = [row for row in samples if row["split"] == "test"]
    return raw, smoke, test


def run(directory, cache, manifest):
    raw, smoke, test = benchmark_samples(manifest)
    samples = smoke + test
    estimate = len(samples) * sum(STAGE_ESTIMATES.values())
    if estimate > RUN_CAP:
        raise RunStopped("The conservative whole-run estimate exceeds the $10 limit.")
    print(f"Whole-run conservative estimate: USD {estimate:.4f}; zero retries.", flush=True)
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
    keys = {stage: os.getenv("GEMINI_API_KEY" if stage == "gemini" else "OPENAI_API_KEY")
            for stage in MODEL_IDS}
    if not all(keys.values()):
        raise ValueError("OPENAI_API_KEY and GEMINI_API_KEY are required.")
    directory.mkdir(parents=True, exist_ok=True)
    protocol = {
        "manifest_sha256": MANIFEST_SHA256, "models": MODEL_IDS, "questions": providers.BOX_QUESTIONS,
        "defect_threshold": providers.DEFECT_THRESHOLD, "terra_schema": providers.FORMAT,
        "terra_max_output_tokens": providers.MAX_OUTPUT_TOKENS, "terra_reasoning": "low",
        "dev_smoke_ids": [row["id"] for row in smoke],
        "concurrent_samples": WORKERS, "automatic_retries": 0,
        "cascade_estimation": "replay routing against shared live Terra checks",
    }
    with run_lock(directory):
        protocol_path = directory / "protocol.json"
        if protocol_path.exists() and read_json(protocol_path) != protocol:
            raise ValueError("The evaluation protocol differs. Use a new output directory.")
        write_json(protocol_path, protocol)
        (directory / "manifest.json").write_bytes(raw)
        journal = Journal(directory / "requests.jsonl")
        remaining = {(row["id"], stage) for row in samples for stage in MODEL_IDS} - journal.outcomes.keys()
        if journal.reserved + sum(STAGE_ESTIMATES[stage] for _, stage in remaining) > RUN_CAP:
            raise RunStopped("Recorded spend plus the remaining reserve exceeds the run budget.")

        def work(sample):
            with requests.Session() as session:
                for stage in MODEL_IDS:
                    journal.call(sample["id"], stage, lambda: providers.request_stage(
                        session, keys[stage], stage, sample, packed[sample["id"]],
                    ))

        def run_split(label, rows):
            pending = [row for row in rows if any((row["id"], stage) in remaining for stage in MODEL_IDS)]
            print(f"{label}: {len(pending)} pending boxes.", flush=True)
            with ThreadPoolExecutor(max_workers=WORKERS) as pool:
                for index, _ in enumerate(pool.map(work, pending), 1):
                    if index % 16 == 0 or index == len(pending):
                        print(f"{label}: {index}/{len(pending)} boxes processed.", flush=True)

        run_split("dev", smoke)
        valid = {
            stage: sum(set(journal.outcomes[row["id"], stage].get("checks" if stage == "terra" else "scores", {}))
                       == providers.BOX_QUESTIONS.keys() for row in smoke)
            for stage in MODEL_IDS
        }
        print(f"Development check: {valid}", flush=True)
        if any(count != len(smoke) for count in valid.values()):
            raise RunStopped("Development requests did not all return both valid checks. Inspect the journal.")
        write_json(directory / "dev-check.json", valid)
        run_split("test", test)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cache", type=Path, default=ROOT / ".cache")
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    args = parser.parse_args()
    try:
        args.cache.mkdir(parents=True, exist_ok=True)
        run(args.output, args.cache, args.manifest)
    except (RunStopped, OSError, ValueError, requests.RequestException) as exc:
        parser.exit(1, f"Benchmark stopped: {exc}\n")


if __name__ == "__main__":
    main()
