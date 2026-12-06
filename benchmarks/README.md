# Reproduce the BoxCheck benchmark

The [published benchmark](results/box-checks/README.md) measures identity and box fit on 320 fixed [VisVerify-Bench](https://huggingface.co/datasets/FaisaI/VisVerify-Bench) crops. An eight-box development check validates both questions before the test run. Luna, Gemini Decision 1 and Terra each receive the same outlined crops, English class name and available definition. Ground truth stays in the evaluator.

Install the provider extra from the repository root and set `OPENAI_API_KEY` and `GEMINI_API_KEY` in your environment or repository `.env`.

```bash
.venv/bin/python -m pip install ".[providers]"
.venv/bin/python -m benchmarks.live_cascade --output benchmarks/results/my-run
.venv/bin/python -m benchmarks.live_report benchmarks/results/my-run
```

On Windows PowerShell, use `.\.venv\Scripts\python.exe`. The runner verifies published crop hashes and downloads any missing crops to its local cache. Use the same output directory to continue pending stages. Request attempts already recorded in the journal are retained.

A run makes up to 328 requests per model with zero automatic retries. Check prices before running. The report uses measured usage from all three models and replays each route with the same Terra checks. [Luna pricing](https://developers.openai.com/api/docs/guides/decisions#pricing-and-availability) · [Gemini pricing](https://aistudio.google.com/docs/pricing#gemini-decision) · [Terra pricing](https://developers.openai.com/api/docs/models/gpt-6.1-terra)

```bash
.venv/bin/python -m unittest discover -s tests -v
.venv/bin/python -m unittest discover -s benchmarks/tests -v
```
