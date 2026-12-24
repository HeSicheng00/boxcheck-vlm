# Reproduce the BoxCheck benchmark

The [published benchmark](results/box-checks/README.md) measures identity and box fit on 320 fixed [VisVerify-Bench](https://huggingface.co/datasets/FaisaI/VisVerify-Bench) crops and includes Gemini Decision 1 results. New runs use Gemini Decision 2. An eight-box development check validates both questions before the test run. Each model receives the same outlined crops, English class name and available definition. Ground truth stays in the evaluator.

Install the provider extra from the repository root and set `OPENAI_API_KEY` and `GEMINI_API_KEY` in your environment or repository `.env`.

```bash
.venv/bin/python -m pip install ".[providers]"
.venv/bin/python -m benchmarks.live_cascade --output benchmarks/results/my-run
.venv/bin/python -m benchmarks.live_report benchmarks/results/my-run
```

On Windows PowerShell, use `.\.venv\Scripts\python.exe`. The runner verifies published crop hashes and downloads any missing crops to its local cache. Use the same output directory to continue pending stages. Request attempts already recorded in the journal are retained.

A run makes up to 328 requests per model with zero automatic retries. Check prices before running. The report uses measured usage from all three models and replays each route with the same Terra checks. [Luna pricing](https://developers.openai.com/api/docs/guides/decisions#pricing-and-availability) · [Gemini Decision 2 pricing](https://aistudio.google.com/docs/pricing#gemini-decision-2) · [Terra pricing](https://developers.openai.com/api/docs/models/gpt-6.1-terra)

## Compare Gemini Decision 2 with Decision 1

This run requests Gemini Decision 2 once per crop on 48 development and 320 held-out English samples. It reads Decision 1 and Terra verdicts from the published benchmark. The report compares both models at `0.80` and evaluates cutoffs selected on the development set. Set `GEMINI_API_KEY` and check the whole-run cost before running. [Gemini Decision 2 pricing](https://aistudio.google.com/docs/pricing#gemini-decision-2)

```bash
.venv/bin/python -m benchmarks.gemini_decision_comparison --output benchmarks/results/my-decision-2
.venv/bin/python -m benchmarks.gemini_decision_comparison_report benchmarks/results/my-decision-2
```

```bash
.venv/bin/python -m unittest discover -s tests -v
.venv/bin/python -m unittest discover -s benchmarks/tests -v
```
