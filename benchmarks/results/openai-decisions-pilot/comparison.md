# Gemini Decision 1 vs. GPT-6 Luna

Both native Decisions endpoints received the same cropped images and class definitions. OpenAI receives the original Gemini rubric wording in its predicate instructions.

## Matched test results at the 0.50 defect threshold

| Prompt | Provider | Accuracy | Defect recall | False alarms | Box position errors found |
| --- | --- | ---: | ---: | ---: | ---: |
| baseline | gemini | 73/96 (76.0%) | 30/48 (62.5%) | 5/48 (10.4%) | 4/16 (25.0%) |
| baseline | openai | 62/96 (64.6%) | 23/48 (47.9%) | 9/48 (18.8%) | 3/16 (18.8%) |
| criteria | gemini | 72/96 (75.0%) | 27/48 (56.2%) | 3/48 (6.2%) | 3/16 (18.8%) |
| criteria | openai | 67/96 (69.8%) | 32/48 (66.7%) | 13/48 (27.1%) | 8/16 (50.0%) |

For the **baseline** prompt, Luna minus Gemini was **-11.5 percentage points** (paired 95% bootstrap CI -20.8 to -3.1, 96/96 matched samples).

For the **criteria** prompt, Luna minus Gemini was **-5.2 percentage points** (paired 95% bootstrap CI -12.5 to +2.1, 96/96 matched samples).

## Test routing at each model's dev threshold

| Prompt | Provider | Pass threshold | Good boxes passed | Bad boxes passed | Good boxes flagged | Needs review | Failed |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| baseline | gemini | 0.10 | 0 | 0 | 1 | 82/96 (85.4%) | 0 |
| baseline | openai | 0.00 | 0 | 0 | 5 | 73/96 (76.0%) | 0 |
| criteria | gemini | 0.10 | 1 | 0 | 2 | 78/96 (81.2%) | 0 |
| criteria | openai | 0.00 | 0 | 0 | 6 | 63/96 (65.6%) | 0 |

Both models use a `0.80` automatic defect threshold. A pass threshold of `0.00` disables auto-pass.

## Usage for both splits

| Provider | Requests | Reported input tokens | List-price cost | Median test latency |
| --- | ---: | ---: | ---: | ---: |
| gemini | 120 | 164,437 | $0.0164 | 1,094 ms |
| openai | 120 | 78,911 | $0.0079 | 275 ms |

Latency includes client and network time from separate runs. The balanced pilot is small and does not estimate production error prevalence.

[Luna run](README.md) · [Gemini run](../decision1-prompt-pilot/README.md) · [Reproduction](../../README.md)
