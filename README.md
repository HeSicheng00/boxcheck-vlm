# boxcheck-vlm

[![CI](https://github.com/HeSicheng00/boxcheck-vlm/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/HeSicheng00/boxcheck-vlm/actions/workflows/ci.yml)

**Find questionable boxes in COCO annotations and detector predictions.**

BoxCheck looks at each outlined crop and asks whether it points to the proposed class and whether it fits the visible object. Screen with **GPT-6 Luna** or **Gemini Decision 2**, then send uncertain boxes to **GPT-6.1 Terra** for review. Open the results beside the original image.

[Try the offline demo](#try-the-offline-demo) · [Audit a COCO dataset](#audit-a-coco-dataset) · [Benchmark](#benchmark) · [Python API](#python-api)

![BoxCheck cascade. A COCO box is cropped with its outline and screened for identity and box fit. Either score at or above 0.80 flags the box directly. Other boxes go to Terra. The report shows both checks and their evidence.](docs/assets/cascade-guide.png)

## Try the offline demo

Use Python 3.12 or newer and run the commands from the repository root.

**macOS / Linux**

```bash
python3 -m venv .venv
.venv/bin/python -m pip install .
.venv/bin/boxcheck demo --output demo-report
```

Open `demo-report/index.html` in a browser, or use `open demo-report/index.html` on macOS and `xdg-open demo-report/index.html` on a Linux desktop.

**Windows PowerShell**

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install .
.\.venv\Scripts\boxcheck.exe demo --output .\demo-report
Invoke-Item .\demo-report\index.html
```

![Offline BoxCheck report showing a forklift whose identity passes while the box fit is flagged.](docs/assets/report-preview.png)

*The demo uses public-domain warehouse photos and scripted verdicts. It runs without API credentials.* [Photo credits](boxcheck/demo_assets/PHOTO_CREDITS.md)

## Audit a COCO dataset

Point BoxCheck to a COCO annotations file and the matching image directory. Set API keys in your environment or in a `.env` file at the repository root. Environment variables take precedence.

| Mode | Who checks the boxes | API keys |
| --- | --- | --- |
| `luna-terra` | Luna screens, Terra reviews | `OPENAI_API_KEY` |
| `gemini-terra` | Gemini Decision 2 screens, Terra reviews | `GEMINI_API_KEY`, `OPENAI_API_KEY` |
| `terra` | Terra reviews every valid box | `OPENAI_API_KEY` |
| `mock` | Scripted checks for validating your local pipeline | None |

**macOS / Linux**

```bash
.venv/bin/python -m pip install ".[providers]"
.venv/bin/boxcheck audit --annotations instances.json --images images --mode luna-terra --output audit-report --max-boxes 100 --dry-run
.venv/bin/boxcheck audit --annotations instances.json --images images --mode luna-terra --output audit-report --max-boxes 100
```

**Windows PowerShell**

```powershell
.\.venv\Scripts\python.exe -m pip install ".[providers]"
.\.venv\Scripts\boxcheck.exe audit --annotations .\instances.json --images .\images --mode luna-terra --output .\audit-report --max-boxes 100 --dry-run
.\.venv\Scripts\boxcheck.exe audit --annotations .\instances.json --images .\images --mode luna-terra --output .\audit-report --max-boxes 100
```

Use `--predictions results.json` to audit detector output against the image and category index in `--annotations`. Use `--max-images` or `--max-boxes` to limit a run. Add project-specific labels and rules with `--rules rules.json`.

```json
{
  "label_definitions": {"forklift": "A powered industrial truck with forks."},
  "annotation_guidelines": "Enclose the visible object tightly. Ignore its shadow."
}
```

### What the models check

| Check | Examples of defects |
| --- | --- |
| **Identity** | Wrong class, background, or the wrong object inside the outline |
| **Box fit** | A shifted box, a substantial visible part cut off, or too much background |

The Decision model scores both checks in one request. Either defect score at or above `0.80` flags the box directly. Every other box goes to Terra, including boxes with missing scores. Terra provides a verdict for each check. A box passes when both Terra checks pass.

Open `audit-report/index.html` to filter and inspect the results. The report shows the numbered frame, outlined crop, check results and model source. Use `report.json` for COCO IDs, coordinates, Decision scores, confidence and stage outcomes. Run again with the same inputs, settings and output directory to resume from the saved journal.

Use a new output directory when upgrading an audit from Gemini Decision 1 to 2. The default `0.80` threshold still applies. Evaluate it on labeled examples using both checks together to calibrate it for the new model. [Google's migration guide](https://aistudio.google.com/docs/decisions-api#calibration-migration)

## Benchmark

On **320 held-out VisVerify-Bench crops**, the Luna route used 103 fewer Terra calls and cost **26% less** than Terra alone. It missed five fewer bad boxes and flagged seven more good boxes.

| Route | Accuracy | Bad boxes missed | Good boxes flagged | Unresolved | Terra calls | Model cost |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| GPT-6.1 Terra | 250/320 (78.1%) | 21 | 49 | 0 | 320 | $0.2695 |
| GPT-6 Luna → Terra | 248/320 (77.5%) | 16 | 56 | 0 | 217 | $0.1990 |
| Gemini Decision 1 → Terra | 251/320 (78.4%) | 20 | 49 | 0 | 270 | $0.2692 |

All three models were called on each test crop. The cascade rows replay routing with the measured Decision scores and a shared set of Terra verdicts. Each cascade cost includes all 320 Decision requests and the Terra requests selected by that route. USD estimates use reported token usage. Unresolved defective boxes count as misses. [Full results and logs](benchmarks/results/box-checks/README.md) · [Reproduce the benchmark](benchmarks/README.md)

## Python API

`audit_frame()` runs the identity and fit checks on each outlined crop and checks the numbered image for missing detections. Supply a `DecisionAdapter` to run it inside your own workflow.

```python
from pathlib import Path

from boxcheck import Detection, Frame, MockAdapter, ModelConfig, ProjectRules, audit_frame

report = audit_frame(
    Frame("frame-01", Path("frame.png").read_bytes()),
    [Detection("object-42", "forklift", (12.5, 18, 81, 60))],
    ProjectRules(frozenset({"forklift"}), annotation_guidelines="Enclose the visible object."),
    ModelConfig(provider="mock", model_id="example"),
    adapter=MockAdapter(),
)

for check in report.detections[0].checks:
    print(check.kind, check.status)
print(report.missed_detection.status)
```

The API takes half-open `(left, top, right, bottom)` pixel coordinates. Adapters implement `decide(task: CheckTask) -> Decision` and can attach evidence or raise a structured `AdapterError`. The report retains per-check failures and reports whether execution was complete, partial, or failed.
