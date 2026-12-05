# boxcheck-vlm

**Audit object detection annotations with fewer VLM calls.**

Open a COCO dataset, flag questionable boxes, and review the results beside the original image. Run **GPT-6.1 Terra**, a vision-language model, on every box. Or use **GPT-6 Luna**, a lower-cost decision model, to flag clear defects and send the remaining boxes to Terra for review.

[Try the offline demo](#try-the-offline-demo) · [Audit your dataset](#audit-your-dataset) · [Compare benchmark results](#benchmark-results) · [Python API](#python-api)

![The offline audit report with numbered boxes on a real warehouse photo and a flagged forklift crop.](docs/assets/report-preview.png)

*Actual offline report using public-domain warehouse photographs. The example boxes and verdicts are scripted.* [Photo credits](boxcheck/demo_assets/PHOTO_CREDITS.md)

## Try the offline demo

Requires Python 3.12 or newer. Run the commands from the repository root.

**macOS / Linux**

```bash
python3 -m venv .venv
.venv/bin/python -m pip install .
.venv/bin/boxcheck demo --output demo-report
```

Open `demo-report/index.html` in a browser. Use `open demo-report/index.html` on macOS or `xdg-open demo-report/index.html` on a Linux desktop.

**Windows PowerShell**

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install .
.\.venv\Scripts\boxcheck.exe demo --output .\demo-report
Invoke-Item .\demo-report\index.html
```

The demo runs offline without credentials. Filter by verdict or category in `index.html`. Open `report.json` for original COCO IDs, coordinates, and model stages.

## Audit your dataset

Reuse the `.venv` from the demo. Set `OPENAI_API_KEY` in your environment or in a `.env` file at the repository root. The environment takes precedence. Check the `--dry-run` estimate before running the live audit.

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

| Option | Behavior |
| --- | --- |
| `--mode terra` | One Terra verdict for every valid candidate box. |
| `--mode luna-terra` | Luna flags scores at or above `0.80`. Terra handles lower scores and single-case Luna failures. |
| `--mode mock` | Scripted pass verdicts for checking the pipeline on your data. The demo also includes a flag and an unresolved box. |
| `--predictions results.json` | Audits the COCO results array. Images and category names come from `--annotations`. |
| `--rules rules.json` | Supplies English `label_definitions` and `annotation_guidelines`. |
| `--max-images`, `--max-boxes` | Bounds the input in file order. |

Open `audit-report/index.html` to browse the results. The output directory also contains `report.json`, local evidence images, and a stage journal. Reuse the same output directory with identical inputs and settings to resume without repeating recorded calls. The provider receives the marked crop and its English review context. The CLI scores existing boxes. Full-frame missed-object evaluation is a separate workflow.

This example adds a class definition and a project rule.

```json
{
  "label_definitions": {"forklift": "A powered industrial truck with forks."},
  "annotation_guidelines": "Enclose the visible object tightly. Ignore its shadow."
}
```

## Benchmark results

### Live comparison on 320 held-out boxes

**Luna → Terra reduced model cost by 25% on this sample.** It found four more bad boxes overall and flagged six more correct boxes. Model cost excludes human review.

![Live cost comparison for 320 boxes. Terra alone cost $0.2336 and Luna to Terra cost $0.1753.](docs/assets/live-cost.png)

| Route | Accuracy | Bad boxes missed¹ | Good boxes flagged | Position errors found | Terra calls | Model cost | P95² |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Terra alone | 253/320 (79.1%) | 28/160 | 39/160 | 30/40 | 320 | $0.2336 | 3.70 s |
| Luna → Terra | 251/320 (78.4%) | 24/160 | 45/160 | 34/40 | 219 | $0.1753 | 3.44 s |

¹ A defective box with an unresolved verdict counts as a miss. ² Sum of the measured model requests for a box, including network time. The cascade also made 320 Luna calls, included in its cost. [Live results and raw journal](benchmarks/results/live-cascade/README.md)

### Model and cascade pilot on 96 held-out boxes

The Decision APIs evaluated two prompt variants per request. The table shows the higher-accuracy prompt for each standalone model and the full estimated charge for its paired requests. The cascade costs include the first-stage calls and the Terra calls selected by offline replay. Both tables exclude the development splits.

| Model or route | Prompt | Accuracy | Bad boxes missed | Good boxes flagged | Model calls | Model cost |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Gemini Decision 1 | Baseline | 73/96 (76.0%) | 18 | 5 | 96 | $0.0132 |
| GPT-6 Luna | Criteria | 67/96 (69.8%) | 16 | 13 | 96 | $0.0064 |
| GPT-6.1 Terra | Criteria | 73/96 (76.0%) | 9 | 14 | 96 | $0.0725 |
| Gemini → Terra, offline replay | Criteria | 74/96 (77.1%) | 8 | 14 | 96 + 78 | $0.0747 |
| Luna → Terra, offline replay | Criteria | 73/96 (76.0%) | 6 | 17 | 96 + 63 | $0.0559 |

![Prompt experiment on 96 boxes, comparing Gemini Decision 1 and GPT-6 Luna for overall accuracy and box placement.](benchmarks/results/openai-decisions-pilot/provider-comparison.png)

[Prompt comparison and raw results](benchmarks/results/openai-decisions-pilot/comparison.md) · [Cascade replay](benchmarks/results/terra-cascade-pilot/README.md) · [Reproduce the benchmarks](benchmarks/README.md) · [VisVerify-Bench dataset](https://huggingface.co/datasets/FaisaI/VisVerify-Bench)

## Python API

The library also exposes `audit_frame()` for callers that want three independent box checks and a frame-level missed-detection check. The CLI uses a single combined box verdict per provider call.

```python
from pathlib import Path

from boxcheck import Detection, Frame, MockAdapter, ModelConfig, ProjectRules, audit_frame

report = audit_frame(
    Frame("frame-01", Path("frame.png").read_bytes()),
    [Detection("object-42", "rectangle", (12.5, 18, 81, 60))],
    ProjectRules(frozenset({"rectangle"}), annotation_guidelines="Draw tight boxes."),
    ModelConfig(provider="mock", model_id="example"),
    adapter=MockAdapter(),
)
print(report.status, report.missed_detection.status)
```

The Python API uses half-open pixel coordinates `(left, top, right, bottom)` on the stored pixel grid. Right and bottom may equal the image dimensions. Invalid boxes, duplicate detection IDs, undecodable images, and provider mismatches raise `InputValidationError` before model calls. Each valid check returns `pass`, `defect`, or `review`, and a failed check retains its failure reason. A frame is `complete`, `partial`, or `failed` according to whether all, some, or none of its checks returned verdicts.

Custom adapters expose a `provider` string and implement `decide(task: CheckTask) -> Decision`. The task contains the English question, rules, model configuration and image view. Box tasks use a PNG crop with 10% padding and an exclusive `crop_bbox`. Frame tasks use a numbered PNG or the original bytes when no boxes exist. Return a `Decision` with optional evidence, or raise `AdapterError` for a structured failure. `MockAdapter` accepts scripted outcomes keyed by `(CheckKind, detection_id)`, with `None` for the frame check.
