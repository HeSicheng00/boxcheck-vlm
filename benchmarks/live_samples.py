"""Prepare unused VisVerify-Bench crops for the live cascade experiment."""

from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import random

from benchmarks.visverify import (
    DATASET, DOMAINS, FAMILIES, HUB_API, download_image, get_split, public_get, read_json, write_json,
)

SEED = 71207
GROUPS = {**FAMILIES, "mixed": {"class_and_box"}}
DEFECT_FAMILIES = ("mixed", "geometry", "wrong_target", "class_swap")
SIZES = {"dev": 48, "test": 320}


def select(rows, split, excluded_ids, used_photos):
    rng = random.Random(SEED + (split == "test"))
    candidates = defaultdict(list)
    for entry in sorted(rows, key=lambda entry: entry["row"]["id"]):
        row = entry["row"]
        if row["id"] in excluded_ids or not row["photo_key"] or row["photo_key"] in used_photos:
            continue
        for family, errors in GROUPS.items():
            if row["error_type"] in errors:
                candidates[family, row["domain"], row["error_type"]].append(entry)
                break
    for group in candidates.values():
        rng.shuffle(group)

    picked = []
    for index, domain in enumerate(DOMAINS):
        quota = {family: 5 if split == "test" else int(index % 4 != offset)
                 for offset, family in enumerate(DEFECT_FAMILIES)}
        quota["correct"] = 20 if split == "test" else 3
        for family, count in quota.items():
            error_counts = Counter()
            for _ in range(count):
                for error in sorted(GROUPS[family], key=lambda value: (error_counts[value], value)):
                    pool = candidates[family, domain, error]
                    while pool and pool[-1]["row"]["photo_key"] in used_photos:
                        pool.pop()
                    if pool:
                        entry = pool.pop()
                        used_photos.add(entry["row"]["photo_key"])
                        picked.append((family, entry))
                        error_counts[error] += 1
                        break
                else:
                    raise ValueError(f"Insufficient new {split} rows for {domain}/{family}.")
    rng.shuffle(picked)
    return picked


def prepare(directory, cache, historical_root):
    path = directory / "manifest.json"
    if path.exists():
        raise ValueError("The live manifest already exists. Use it or choose a new output directory.")
    prior = [p for p in Path(historical_root).glob("*/manifest.json") if p.resolve() != path.resolve()]
    if not prior:
        raise ValueError("Expected prior manifests to exclude from the live run.")
    prior_rows = [row for file in prior for row in read_json(file)["samples"]]
    excluded_ids = {row["id"] for row in prior_rows}
    used_photos = {row["photo_key"] for row in prior_rows}
    revision = public_get(HUB_API).json()["sha"]
    cache.mkdir(parents=True, exist_ok=True)
    samples = []
    for split, size in SIZES.items():
        chosen = select(get_split(split), split, excluded_ids, used_photos)
        if len(chosen) != size:
            raise ValueError(f"Expected {size} {split} samples.")
        with ThreadPoolExecutor(max_workers=8) as pool:
            samples.extend(pool.map(lambda item: download_image(item, cache), chosen))
        print(f"Prepared {size} new {split} crops.", flush=True)
    if public_get(HUB_API).json()["sha"] != revision:
        raise ValueError("Dataset revision changed during preparation.")
    write_json(path, {"dataset": DATASET, "hub_revision": revision, "seed": SEED,
                      "excluded_historical_samples": len(excluded_ids), "samples": samples})
