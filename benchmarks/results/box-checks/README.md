# Identity and box fit on VisVerify-Bench

Luna, Gemini Decision 1 and Terra each checked the same 320 held-out crops. The 160 defective boxes include class swaps, geometry errors, wrong targets and mixed errors. Each cascade directly flags a box when either Decision defect score reaches `0.80`. Terra's measured verdict and usage are shared across the routing replays.

| Route | Accuracy | Missed defects | Good boxes flagged | Unresolved | Terra calls | Model cost |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Terra | 250/320 (78.1%) | 21 | 49 | 0 | 320 | $0.2695 |
| Luna → Terra (replay) | 248/320 (77.5%) | 16 | 56 | 0 | 217 | $0.1990 |
| Gemini Decision 1 → Terra (replay) | 251/320 (78.4%) | 20 | 49 | 0 | 270 | $0.2692 |

Unresolved defective boxes count as misses. Each cascade includes 320 Decision calls. Costs use reported tokens and standard USD list prices. A plus sign indicates unknown usage. Replay counts and costs describe routing on this sample.

Measured cost for all three providers was $0.3350 on the test set and $0.0079 on the eight developer samples.

## Correct verdicts by benchmark error type

| Error type | Terra | Luna → Terra | Gemini Decision 1 → Terra |
| --- | ---: | ---: | ---: |
| `box_background` | 24/24 | 24/24 | 24/24 |
| `box_off` | 15/16 | 16/16 | 15/16 |
| `box_slightly_off` | 11/16 | 13/16 | 11/16 |
| `box_very_off` | 8/8 | 8/8 | 8/8 |
| `box_wrong_object` | 8/16 | 8/16 | 8/16 |
| `class_and_box` | 38/40 | 38/40 | 38/40 |
| `class_swap_cross_domain` | 15/16 | 16/16 | 16/16 |
| `class_swap_random` | 14/16 | 15/16 | 14/16 |
| `class_swap_similar` | 6/8 | 6/8 | 6/8 |
| `none` | 111/160 | 104/160 | 111/160 |

[Sample manifest](manifest.json) · [Protocol](protocol.json) · [Per-box outcomes](summary.json) · [Provider journal](requests.jsonl)
