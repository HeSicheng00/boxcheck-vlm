# Box identity and box fit as separate questions

Luna and Gemini Decision 1 each scored two named questions per image on the same 48 development and 320 held-out VisVerify-Bench crops used for the original single question.

## Direct flags at 0.80

| Model | Corruption family | Boxes | Combined question | Identity | Fit | Either split question |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| luna | class_swap | 40 | 27 | 23 | 8 | 25 |
| luna | geometry | 40 | 8 | 4 | 11 | 14 |
| luna | wrong_target | 40 | 20 | 18 | 16 | 21 |
| luna | mixed | 40 | 21 | 12 | 14 | 20 |
| luna | correct | 160 | 25 | 9 | 17 | 23 |
| gemini | class_swap | 40 | 21 | 22 | 0 | 22 |
| gemini | geometry | 40 | 1 | 0 | 0 | 0 |
| gemini | wrong_target | 40 | 10 | 9 | 0 | 9 |
| gemini | mixed | 40 | 14 | 16 | 0 | 16 |
| gemini | correct | 160 | 1 | 3 | 0 | 3 |

## Terra routing replay

Terra's historical single-run verdict and usage are reused for every replay. Costs include the Decision requests and the simulated Terra reviews. Unresolved defective boxes count as misses. Auto-pass cutoffs were selected on dev from 0.05, 0.10, 0.15 and 0.20, requiring zero dev defects to pass. Frozen cutoffs were Luna 0.1 and Gemini 0.2.

| Model | Prompt and policy | Auto-pass | Bad auto-pass | Terra reviews | Correct / 320 | Missed | False alarms | Projected USD |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| luna | combined | 0 | 0 | 219 | 249 | 20 | 51 | $0.1767 |
| luna | split | 0 | 0 | 217 | 249 | 22 | 49 | $0.1796 |
| luna | split_with_auto_pass | 68 | 17 | 149 | 248 | 31 | 41 | $0.1305 |
| gemini | combined | 0 | 0 | 273 | 253 | 28 | 39 | $0.2475 |
| gemini | split | 0 | 0 | 270 | 254 | 27 | 39 | $0.2461 |
| gemini | split_with_auto_pass | 19 | 2 | 251 | 255 | 27 | 38 | $0.2337 |

A plus sign on costs indicates missing usage.

[Prompt protocol](protocol.json) · [Per-box scores and cost](summary.json) · [Requests](requests.jsonl)
