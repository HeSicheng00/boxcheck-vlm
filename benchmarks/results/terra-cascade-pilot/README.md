# Terra-only audit and Decisions cascade

Terra audited the same 96 marked VisVerify-Bench crops through the Responses API. Its single binary question used the existing criteria prompt and low reasoning effort. Each cascade replays the saved criteria scores with the frozen development thresholds. Only the review band takes a Terra verdict.

| Route | Correct / planned | Defects found | Bad boxes passed | Good boxes flagged | Position errors found | Unresolved |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Terra only | 73/96 (76.0%) | 39/48 | 9 | 14 | 13/16 | 0 |
| Gemini Decision 1 → Terra | 74/96 (77.1%) | 40/48 | 8 | 14 | 13/16 | 0 |
| GPT-6 Luna → Terra | 73/96 (76.0%) | 42/48 | 6 | 17 | 14/16 | 0 |

## Requests and list-price cost

| Route | Decision calls | Terra calls | Terra calls saved | Test cost |
| --- | ---: | ---: | ---: | ---: |
| Terra only | 0 | 96 | 0 | $0.0725 |
| Gemini Decision 1 → Terra | 96 | 78 | 18 | $0.0747 |
| GPT-6 Luna → Terra | 96 | 63 | 33 | $0.0559 |

The cascade costs include a first-stage call for every test image and Terra usage only on routed images. First-stage calls were recorded during the earlier paired-prompt benchmark, so their quoted cost includes both questions. The cascades are offline replays. Test costs exclude the earlier development runs.

The full Terra run reported 42,379 input tokens and 6,015 output tokens, including reasoning.

[Raw Terra results](test.jsonl) · [Protocol](protocol.json) · [Per-box cascade decisions](cascade.json)
