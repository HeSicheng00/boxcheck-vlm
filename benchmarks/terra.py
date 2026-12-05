"""Run the full-coverage Terra baseline on the frozen detection test sample."""

import argparse
from hashlib import sha256
from io import BytesIO
import json
import os
from pathlib import Path

from PIL import Image
import requests

from benchmarks.visverify import (
    OPENAI_CONTEXT_LIMIT, SPLIT_SIZE, class_context, load_benchmark_env, openai_questions,
    read_json, read_results, read_sample_image, write_json,
)

from boxcheck.providers import (
    ENDPOINT, ESTIMATED_INPUT_CEILING, FORMAT, IMAGE_DIMENSION_LIMIT, MAX_OUTPUT_TOKENS,
    MODEL, list_price, parse_response, payload, request_verdict,
)

QUESTION = openai_questions()[1]["instructions"]


def run(source, directory, cache, limit):
    source_manifest = source / "manifest.json"
    manifest_bytes = source_manifest.read_bytes()
    manifest = read_json(source_manifest)
    samples = [row for row in manifest["samples"] if row["split"] == "test"]
    ids = {row["id"] for row in samples}
    if len(samples) != SPLIT_SIZE["test"] or len(ids) != len(samples):
        raise ValueError("The frozen manifest must contain 96 distinct test IDs.")

    protocol = {
        "model": MODEL, "endpoint": ENDPOINT, "manifest_sha256": sha256(manifest_bytes).hexdigest(),
        "prompt": QUESTION, "reasoning_effort": "low", "image_detail": "high", "response_format": FORMAT,
        "max_output_tokens": MAX_OUTPUT_TOKENS, "cache_mode": "explicit_without_breakpoints",
    }
    protocol_path = directory / "protocol.json"
    if protocol_path.exists() and read_json(protocol_path) != protocol:
        raise ValueError("Protocol changed. Use a new output directory.")
    result_path = directory / "test.jsonl"
    done = read_results(result_path)
    if not done.keys() <= ids:
        raise ValueError("Existing results do not match the frozen manifest.")
    pending = [row for row in samples if row["id"] not in done][:limit]
    if not pending:
        print("All requested test IDs already have results.")
        return
    load_benchmark_env()
    key = os.getenv("OPENAI_API_KEY")
    if not key:
        raise ValueError("OPENAI_API_KEY is missing.")

    cache.mkdir(parents=True, exist_ok=True)
    images = []
    for sample in pending:
        data = read_sample_image(sample, cache)
        with Image.open(BytesIO(data)) as image:
            if max(image.size) > IMAGE_DIMENSION_LIMIT:
                raise ValueError("A crop exceeds the dimensions used for the cost estimate.")
        if len((class_context(sample) + QUESTION + json.dumps(FORMAT)).encode("utf-8")) > 4096:
            raise ValueError("Text exceeds the length used for the cost estimate.")
        images.append(data)
    write_json(protocol_path, protocol)
    (directory / "manifest.json").write_bytes(manifest_bytes)
    worst_request = (OPENAI_CONTEXT_LIMIT * 2 + MAX_OUTPUT_TOKENS * 7.5) / 1_000_000
    known_costs = [list_price(row.get("usage", {})) for row in done.values()]
    reserved = sum(worst_request if cost is None else cost for cost in known_costs)
    print(f"Terra: {len(pending)} new requests, zero retries.", flush=True)
    with requests.Session() as session, result_path.open("a", encoding="utf-8") as output:
        for index, (sample, image) in enumerate(zip(pending, images, strict=True), 1):
            if reserved + worst_request > 10:
                raise ValueError("The next request could exceed the $10 run limit.")
            row = request_verdict(session, key, sample, image)
            output.write(json.dumps(row) + "\n")
            output.flush()
            usage = row.get("usage", {})
            cost = list_price(usage)
            reserved += worst_request if cost is None else cost
            if usage.get("input_tokens", 0) > ESTIMATED_INPUT_CEILING:
                raise ValueError("Actual input usage exceeded the declared estimate. Recalculate before continuing.")
            if row.get("error"):
                print(f"{row['id']}: {row['error']} {row.get('provider_status', '')}", flush=True)
                if (not done and index == 1) or row["error"] in {"http_400", "http_401", "http_403", "http_404", "http_429"}:
                    raise ValueError("Check the recorded provider error before continuing.")
            if index % 12 == 0 or index == len(pending):
                print(f"Terra: {index}/{len(pending)} new requests attempted.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Directory of a completed Decisions run with the frozen manifest.")
    parser.add_argument("output", type=Path)
    parser.add_argument("--cache", type=Path, default=Path(__file__).with_name(".cache"))
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    if args.source.resolve() == args.output.resolve():
        parser.error("Use a separate output directory for Terra.")
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive.")
    try:
        run(args.source, args.output, args.cache, args.limit)
    except (ValueError, OSError, requests.RequestException) as exc:
        parser.exit(1, f"Terra run stopped: {exc}\n")


if __name__ == "__main__":
    main()
