"""Run the live, optional Luna → Terra benchmark on new VisVerify-Bench crops."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from hashlib import sha256
from io import BytesIO
import json
import os
from pathlib import Path
from threading import Event, Lock

from PIL import Image
import requests

from benchmarks import terra
from benchmarks.live_samples import SIZES, prepare
from benchmarks.summarize import DEFECT_THRESHOLD, score
from benchmarks.visverify import (
    OPENAI_CONTEXT_LIMIT, OPENAI_MODEL, class_context, load_benchmark_env, openai_input_cost,
    read_json, read_sample_image, score_sample, write_json,
)

INPUT_RESERVE = 4096
WORKERS = 4
RUN_LIMIT_USD = 10.0
LUNA_HARD_USD = OPENAI_CONTEXT_LIMIT * 0.20 / 1_000_000
TERRA_HARD_USD = (OPENAI_CONTEXT_LIMIT * 2 + terra.MAX_OUTPUT_TOKENS * 7.5) / 1_000_000
FATAL_ERRORS = {"http_400", "http_401", "http_402", "http_403", "http_404", "http_429"}
ROOT = Path(__file__).resolve().parent


class RunStopped(RuntimeError):
    pass


def route(luna):
    probability = score(luna, "criteria")
    if probability is None:
        return "luna_failed"
    return "luna_high_defect" if probability >= DEFECT_THRESHOLD else "review"


def stages_for(mode, split, index):
    if split == "dev":
        return ("luna",)
    cascade = ("luna", "fallback")
    if mode == "luna-terra":
        return cascade
    if mode == "terra":
        return ("baseline",)
    return (*cascade, "baseline") if index % 2 == 0 else ("baseline", *cascade)


def stage_price(stage, row):
    usage = row.get("usage", {})
    if not isinstance(usage, dict):
        return None
    return openai_input_cost(usage) if stage == "luna" else terra.list_price(usage)


def hard_price(stage):
    return LUNA_HARD_USD if stage == "luna" else TERRA_HARD_USD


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
            price = stage_price(stage, row)
            self.reserved += hard_price(stage) if price is None else price

    def append(self, event):
        with self.path.open("a", encoding="utf-8") as output:
            output.write(json.dumps(event) + "\n")
            output.flush()
            os.fsync(output.fileno())

    def call(self, identifier, stage, send):
        key = identifier, stage
        ceiling = hard_price(stage)
        with self.lock:
            if self.stop.is_set():
                raise RunStopped("The run is paused.")
            if key in self.outcomes:
                return self.outcomes[key]
            if self.reserved + ceiling > RUN_LIMIT_USD:
                self.stop.set()
                raise RunStopped("Another request could exceed the run's $10 budget.")
            self.append({"event": "started", "id": identifier, "stage": stage})
            self.reserved += ceiling
        result = send()
        with self.lock:
            self.append({"event": "finished", "id": identifier, "stage": stage, "result": result})
            self.outcomes[key] = result
            price = stage_price(stage, result)
            if price is not None:
                self.reserved += price - ceiling
            usage = result.get("usage")
            tokens = usage.get("input_tokens") if isinstance(usage, dict) else None
            if (result.get("error") in FATAL_ERRORS or result.get("request_error") in FATAL_ERRORS
                    or (type(tokens) is int and tokens > INPUT_RESERVE)):
                self.stop.set()
                raise RunStopped(f"Check the recorded API error or usage for {identifier}/{stage} before continuing.")
        return result


@contextmanager
def lock_directory(directory):
    path = directory / ".running"
    # Keep the lock file between invocations so every process locks the same inode.
    with path.open("a+b") as lock:
        if lock.tell() == 0:
            lock.write(b"\0")
            lock.flush()
        lock.seek(0)
        try:
            if os.name == "nt":
                import msvcrt

                msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise RunStopped("Another live cascade invocation holds this output directory.") from exc
        yield


def stage_senders(session, key, sample, image):
    def luna():
        return score_sample(session, key, sample, image, "openai", arms=("criteria",))

    def review():
        return terra.request_verdict(session, key, sample, image)

    return {"luna": luna, "fallback": review, "baseline": review}


def validate_image(sample, data):
    with Image.open(BytesIO(data)) as image:
        if max(image.size) > terra.IMAGE_DIMENSION_LIMIT:
            raise ValueError(f"Crop exceeds the budgeted dimensions for {sample['id']}.")
    prompt = class_context(sample) + terra.QUESTION + json.dumps(terra.FORMAT)
    if len(prompt.encode("utf-8")) > 2048:
        raise ValueError(f"Text exceeds the budgeted length for {sample['id']}.")


def preflight(samples, cache):
    expected = {split: sum(sample["split"] == split for sample in samples) for split in SIZES}
    if expected != SIZES or len(samples) != sum(SIZES.values()):
        raise ValueError("Expected the frozen 48/320 live sample.")
    if len({sample["id"] for sample in samples}) != len(samples) or len({sample["photo_key"] for sample in samples}) != len(samples):
        raise ValueError("The live sample repeats an ID or photo.")
    packed = {}
    for sample in samples:
        data = read_sample_image(sample, cache)
        validate_image(sample, data)
        packed[sample["id"]] = data
    luna = len(samples) * INPUT_RESERVE * 0.20
    terra_bound = 2 * SIZES["test"] * (INPUT_RESERVE * 2 + terra.MAX_OUTPUT_TOKENS * 7.5)
    estimate = (luna + terra_bound) / 1_000_000
    if estimate > RUN_LIMIT_USD:
        raise ValueError("The estimated cost exceeds $10.")
    print(f"Whole-run conservative estimate: USD {estimate:.4f}; zero retries.", flush=True)
    return packed


def run(directory, cache, split, mode, limit):
    manifest_path = directory / "manifest.json"
    samples = read_json(manifest_path)["samples"]
    protocol = {
        "manifest_sha256": sha256(manifest_path.read_bytes()).hexdigest(),
        "luna_model": OPENAI_MODEL, "terra_model": terra.MODEL, "criteria_prompt": terra.QUESTION,
        "luna_question_count": 1, "defect_threshold": DEFECT_THRESHOLD, "auto_pass": False,
        "terra_reasoning": "low", "terra_max_output_tokens": terra.MAX_OUTPUT_TOKENS,
        "max_concurrent_samples": WORKERS,
    }
    path = directory / "protocol.json"
    if path.exists() and read_json(path) != protocol:
        raise ValueError("The protocol changed. Use a separate run directory.")
    if split == "test" and mode != "terra" and not (directory / "dev-check.json").exists():
        raise ValueError("Complete the single-question dev check before running the live cascade.")
    load_benchmark_env()
    key = os.getenv("OPENAI_API_KEY")
    if not key:
        raise ValueError("OPENAI_API_KEY is missing.")
    cache.mkdir(parents=True, exist_ok=True)
    with lock_directory(directory):
        packed = preflight(samples, cache)
        write_json(path, protocol)
        journal = Journal(directory / "requests.jsonl")
        planned = [(index, sample) for index, sample in enumerate(sample for sample in samples if sample["split"] == split)]

        def needs_request(item):
            index, sample = item
            identifier = sample["id"]
            luna = journal.outcomes.get((identifier, "luna"))
            return any(
                (identifier, stage) not in journal.outcomes for stage in stages_for(mode, split, index)
                if stage != "fallback" or luna is None or route(luna) != "luna_high_defect"
            )

        def work(item):
            index, sample = item
            identifier = sample["id"]
            luna = journal.outcomes.get((identifier, "luna"), {})
            with requests.Session() as session:
                senders = stage_senders(session, key, sample, packed[identifier])
                for stage in stages_for(mode, split, index):
                    if stage == "fallback" and route(luna) == "luna_high_defect":
                        continue
                    result = journal.call(identifier, stage, senders[stage])
                    if stage == "luna":
                        luna = result

        pending = [item for item in planned if needs_request(item)][:limit]
        print(f"{split}/{mode}: {len(pending)} samples with pending stages.", flush=True)
        with ThreadPoolExecutor(max_workers=WORKERS) as pool:
            for index, _ in enumerate(pool.map(work, pending), 1):
                if index % 16 == 0 or index == len(pending):
                    print(f"{split}/{mode}: {index}/{len(pending)} samples processed.", flush=True)
        if split == "dev" and all((sample["id"], "luna") in journal.outcomes for _, sample in planned):
            run_dev_check(directory, [sample for _, sample in planned], journal.outcomes)


def run_dev_check(directory, samples, outcomes):
    valid = high = wrong_flags = 0
    for sample in samples:
        result = outcomes[sample["id"], "luna"]
        valid += score(result, "criteria") is not None
        if route(result) == "luna_high_defect":
            high += 1
            wrong_flags += not sample["expected_defect"]
    data = {"sample_count": len(samples), "valid": valid, "flagged_at_0.80": high,
            "good_boxes_flagged": wrong_flags, "defect_threshold": DEFECT_THRESHOLD, "auto_pass": False}
    print(f"Development check: {valid}/{len(samples)} valid; {high} direct defect flags, {wrong_flags} on good boxes.", flush=True)
    if valid != len(samples):
        raise RunStopped("The development calls had missing verdicts. Check the journal before the held-out run.")
    write_json(directory / "dev-check.json", data)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cache", type=Path, default=ROOT / ".cache")
    commands = parser.add_subparsers(dest="command", required=True)
    prepare_args = commands.add_parser("prepare")
    prepare_args.add_argument("--historical", type=Path, default=ROOT / "results")
    run_args = commands.add_parser("run")
    run_args.add_argument("split", choices=tuple(SIZES))
    run_args.add_argument("--mode", choices=("luna-terra", "terra", "paired"), default="luna-terra")
    run_args.add_argument("--limit", type=int)
    args = parser.parse_args()
    try:
        if args.command == "prepare":
            prepare(args.output, args.cache, args.historical)
        else:
            if args.limit is not None and args.limit < 1:
                parser.error("--limit must be positive.")
            if args.split == "dev" and args.mode != "luna-terra":
                parser.error("The development check only runs single-question Luna.")
            run(args.output, args.cache, args.split, args.mode, args.limit)
    except (RunStopped, OSError, ValueError, requests.RequestException) as exc:
        parser.exit(1, f"Live cascade stopped: {exc}\n")


if __name__ == "__main__":
    main()
