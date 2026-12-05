# Reproduce the prompt experiment

The pilot uses the `detection` configuration of [VisVerify-Bench](https://huggingface.co/datasets/FaisaI/VisVerify-Bench), the [Gemini Decisions API](https://aistudio.google.com/docs/decisions-api), and the [OpenAI Decisions API](https://developers.openai.com/api/docs/guides/decisions). Both runs use the same 24 development and 96 held-out test examples. Each API request uses the source `judge_image` with its original outlined box and sends the two prompts as named binary questions. Ground truth, corruption metadata, and IoU stay in the local evaluator.

## Read the published result offline

Open the [provider comparison](results/openai-decisions-pilot/comparison.md), the [Gemini report](results/decision1-prompt-pilot/README.md), or the [Luna report](results/openai-decisions-pilot/README.md). The reports link to the manifest, exact prompts, and per-row API results. A fresh run stores all outputs in its own directory. Images are fetched from the dataset viewer and cached by content hash.

## Run the experiment

Run these commands from the repository root in PowerShell with a Python 3.12 or newer virtual environment at `.venv`. Set `GEMINI_API_KEY` in the environment or in the repository’s `.env`. Environment variables take precedence.

```powershell
.\.venv\Scripts\python.exe -m pip install -e ".[providers]"

$out = '.\benchmarks\results\my-run'
.\.venv\Scripts\python.exe -m benchmarks.visverify --output $out prepare
.\.venv\Scripts\python.exe -m benchmarks.visverify --output $out run dev
.\.venv\Scripts\python.exe -m benchmarks.summarize $out freeze
.\.venv\Scripts\python.exe -m benchmarks.visverify --output $out run test
.\.venv\Scripts\python.exe -m benchmarks.summarize $out report
```

To evaluate the exact published sample instead of resampling, create the new output directory and copy the published `manifest.json` into it before `run dev`. The runner checks each image against its recorded hash and can fetch it from the dataset viewer if the local cache is empty. The `run` commands can continue a partial run by skipping already recorded IDs, including failed requests.

### Repeat with OpenAI on the same samples

From the repository root, set `OPENAI_API_KEY` in the environment or the repository’s `.env`. Use the published Gemini directory below, or substitute your own Gemini run directory with a completed report.

```powershell
$gemini = '.\benchmarks\results\decision1-prompt-pilot'
$openai = '.\benchmarks\results\my-openai-run'
New-Item -ItemType Directory -Path $openai | Out-Null
Copy-Item -LiteralPath (Join-Path $gemini 'manifest.json') -Destination $openai
.\.venv\Scripts\python.exe -m benchmarks.visverify --provider openai --output $openai run dev
.\.venv\Scripts\python.exe -m benchmarks.summarize $openai freeze
.\.venv\Scripts\python.exe -m benchmarks.visverify --provider openai --output $openai run test
.\.venv\Scripts\python.exe -m benchmarks.summarize $openai report
.\.venv\Scripts\python.exe -m benchmarks.compare $gemini $openai
```

Luna receives the exact rule text in its `predicate` instructions and uses high image detail with implicit prompt caching disabled. The comparison measures the two endpoints as configured. Each provider run makes up to 120 requests with zero automatic retries. Check current pricing before running. [Gemini pricing](https://aistudio.google.com/docs/pricing#gemini-decision) · [OpenAI pricing](https://developers.openai.com/api/docs/guides/decisions#pricing-and-availability)

### Audit every box with Terra and replay cascades

From the repository root, reuse both Decisions run directories. Running Terra calls the Responses API once for each of the 96 held-out crops with the criteria prompt. The replay uses the saved probabilities and thresholds to select which Terra verdicts each cascade would use.

```powershell
$gemini = '.\benchmarks\results\decision1-prompt-pilot'
$luna = '.\benchmarks\results\openai-decisions-pilot'
$terra = '.\benchmarks\results\my-terra-run'
.\.venv\Scripts\python.exe -m benchmarks.terra $gemini $terra
.\.venv\Scripts\python.exe -m benchmarks.cascade $terra $gemini $luna
```

The Terra command records attempted IDs for resume and uses zero automatic retries. Its structured binary response uses `true` to indicate a defective box. A refusal or missing verdict remains unresolved. Replaying the completed runs is offline. [Terra pricing](https://developers.openai.com/api/docs/models/gpt-6.1-terra)

### Run the live optional cascade

The live evaluation uses a new VisVerify-Bench manifest and excludes photos already used in previous runs. Luna asks one criteria question and directly flags scores of `0.80` or greater. Terra reviews lower scores and handles individual Luna failures. Its output provides a binary box verdict. The paired mode makes a separate Terra-only request for every test sample so both routes have real latency and usage measurements.

From the repository root, with `OPENAI_API_KEY` in the environment or the repository’s `.env`:

```powershell
$out = '.\benchmarks\results\my-live-cascade'
.\.venv\Scripts\python.exe -m benchmarks.live_cascade --output $out prepare
.\.venv\Scripts\python.exe -m benchmarks.live_cascade --output $out run dev
.\.venv\Scripts\python.exe -m benchmarks.live_cascade --output $out run test --mode paired
.\.venv\Scripts\python.exe -m benchmarks.live_report $out
```

Use `--mode luna-terra` or `--mode terra` on both the `run test` and `live_report` commands for a single route. To reproduce the published sample, copy its manifest into the new directory in place of `prepare`. The runner resumes from the saved stage journal. A request with a recorded start and no recorded response remains unresolved, since its provider outcome is unknown. Check current provider rates before running. [OpenAI Decisions pricing](https://developers.openai.com/api/docs/guides/decisions#pricing-and-availability) · [Terra pricing](https://developers.openai.com/api/docs/models/gpt-6.1-terra)

### Run the benchmark tests offline

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s benchmarks/tests -v
```

## How to read the comparison

The test sample has equal numbers of correct and defective boxes. Its defects are split equally between class swaps, background or wrong-object boxes, and geometry errors. Mixed corruptions are excluded. Coverage across domains and corruption types is designed for a small comparison, so the reported accuracy is specific to this mix.

At the shared `0.50` binary threshold, a higher defect probability marks a box as defective. The main comparison uses rows with valid results from both prompts. Separately, the review policy uses a shared pass threshold selected from the development set and a fixed `0.80` defect threshold. This measures how many boxes the first model could decide on its own and how many problematic boxes would pass. Review routing includes failed requests as a separate outcome.
