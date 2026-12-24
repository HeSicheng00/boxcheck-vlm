"""Installable COCO audit and offline report command."""

import argparse
from contextlib import nullcontext
from hashlib import sha256
import json
import os
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

from . import coco, demo, providers
from .coco_audit import DECISION_STAGES, MODEL_IDS, RUN_CAP, estimate, model_case, run_items, run_lock
from .report import write_report


def credentials(mode):
    try:
        import requests
        from dotenv import load_dotenv
    except ImportError as exc:
        raise ValueError("Install the live provider extra with python -m pip install '.[providers]'.") from exc
    workspace = next((parent for parent in (Path.cwd(), *Path.cwd().parents) if (parent / ".env").is_file()), None)
    if workspace is not None:
        load_dotenv(workspace / ".env", override=False)
    stages = ("terra", DECISION_STAGES[mode]) if mode in DECISION_STAGES else ("terra",)
    keys = {}
    for stage in stages:
        name = "GEMINI_API_KEY" if stage == "gemini" else "OPENAI_API_KEY"
        key = os.getenv(name)
        if not key:
            raise ValueError(f"Set {name} in the environment or repository .env.")
        keys[stage] = key
    return requests.Session(), keys


def audit(annotations, images, mode, output, *, predictions=None, rules=None, max_images=None,
          max_boxes=None, dry_run=False, mock_results=None):
    with TemporaryDirectory(prefix="boxcheck-") as temp:
        work = Path(temp)
        assets = work / "assets"
        assets.mkdir()
        batch = coco.prepare(annotations, images, predictions, rules, assets, max_images, max_boxes)
        candidates = [item for item in batch["items"] if item["status"] == "pending"]
        cases = {item["key"]: model_case(item, batch["guidelines"]) for item in candidates} if mode != "mock" else {}
        estimated = estimate(mode, len(candidates))
        print(f"{len(batch['frames'])} images, {len(candidates)} auditable boxes. "
              f"Worst-route estimate: USD {estimated:.4f}; zero retries.", flush=True)
        if estimated > RUN_CAP:
            raise ValueError("Estimated cost exceeds $10. Reduce --max-boxes and use a new output directory.")
        if dry_run:
            return 0

        # Older fingerprints included Gemini even for modes that never call it.
        models = MODEL_IDS if mode == "gemini-terra" else {**MODEL_IDS, "gemini": "gemini-decision-1"}
        identity = {"mode": mode, "batch": batch, "mock": mock_results, "cases": cases,
                    "models": models, "questions": providers.BOX_QUESTIONS, "schema": providers.FORMAT,
                    "threshold": providers.DEFECT_THRESHOLD, "max_output_tokens": providers.MAX_OUTPUT_TOKENS}
        fingerprint = sha256(json.dumps(identity, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()
        output.mkdir(parents=True, exist_ok=True)
        with run_lock(output):
            if (output / "index.html").exists() and not (output / ".audit.sqlite3").exists():
                raise ValueError("The output directory already contains another report.")
            session, keys = credentials(mode) if cases else (nullcontext(), None)
            with session:
                bill, stopped = run_items(batch, mode, work, output, fingerprint, cases, mock_results or {}, session, keys)
            shutil.copytree(assets, output / "assets", dirs_exist_ok=True)
            write_report(output, batch, mode, bill, stopped)
            print(f"Open {output / 'index.html'}", flush=True)
            if stopped:
                print(stopped, flush=True)
                return 1
        return 0


def positive_int(value):
    parsed = int(value)
    if parsed < 1:
        raise argparse.ArgumentTypeError("Expected a positive integer.")
    return parsed


def main(argv=None):
    parser = argparse.ArgumentParser(prog="boxcheck", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    audit_parser = sub.add_parser("audit", help="Audit boxes from a COCO dataset.")
    for option in ("annotations", "images", "output"):
        audit_parser.add_argument(f"--{option}", type=Path, required=True)
    audit_parser.add_argument("--predictions", type=Path)
    audit_parser.add_argument("--rules", type=Path)
    audit_parser.add_argument("--mode", choices=("mock", "terra", *DECISION_STAGES), required=True)
    audit_parser.add_argument("--max-images", type=positive_int)
    audit_parser.add_argument("--max-boxes", type=positive_int)
    audit_parser.add_argument("--dry-run", action="store_true")
    demo_parser = sub.add_parser("demo", help="Create an offline sample report.")
    demo_parser.add_argument("--output", type=Path, required=True)
    args = vars(parser.parse_args(argv))
    command = args.pop("command")
    try:
        if command == "demo":
            output = args["output"]
            files, images = demo.build(output / "demo-input")
            return audit(files, images, "mock", output, mock_results=demo.MOCK_LABELS)
        return audit(**args)
    except (OSError, ValueError) as exc:
        parser.exit(1, f"Audit stopped: {exc}\n")


if __name__ == "__main__":
    raise SystemExit(main())
