# Live Luna → Terra evaluation

The benchmark uses 320 new, photo-distinct VisVerify-Bench crops across eight domains. The test has equal numbers of correct and defective boxes. Luna flags a defect at `0.80` or higher. The other cascade cases go to Terra.

| Mode | Accuracy | Defects found | Bad boxes passed | Good boxes flagged | Unresolved | Conservative misses |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Terra only | 253/320 (79.1%) | 132/160 | 27 | 39 | 1 | 28 |
| Luna → Terra | 251/320 (78.4%) | 136/160 | 24 | 45 | 0 | 24 |

The live cascade **met** the pilot goal of lower model cost with no increase in conservative misses. It missed 5 defects Terra caught and recovered 9 defects Terra missed. Net misses changed by -4; test cost changed by -25.0%.

## Calls, latency and cost

| Mode | Luna calls | Terra calls | Test cost | Cost per 1,000 boxes | P50 | P95 | Timed boxes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Terra only | 0 | 320 | $0.2336 | $0.730 | 1,734 ms | 3,695 ms | 320/320 |
| Luna → Terra | 320 | 219 | $0.1753 | $0.548 | 1,783 ms | 3,441 ms | 320/320 |

Latency sums the measured, sequential provider calls for each box, including network time. It excludes the paired arm, the benchmark scheduler's queue and local journal writes. Concurrent jobs were capped at four.
The 48 development calls used to check single-question Luna cost $0.0023 at list prices and are separate from the test costs.
A `+` marks a cost with unreported API usage.

## Correct verdicts by error family

| Family | Terra only | Luna → Terra |
| --- | ---: | ---: |
| class_swap | 36/40 (90.0%) | 36/40 (90.0%) |
| correct | 121/160 (75.6%) | 115/160 (71.9%) |
| geometry | 30/40 (75.0%) | 34/40 (85.0%) |
| mixed | 36/40 (90.0%) | 35/40 (87.5%) |
| wrong_target | 30/40 (75.0%) | 31/40 (77.5%) |

## Correct verdicts by benchmark error type

| Error type | Terra only | Luna → Terra |
| --- | ---: | ---: |
| `box_background` | 23/24 (95.8%) | 24/24 (100.0%) |
| `box_off` | 14/16 (87.5%) | 15/16 (93.8%) |
| `box_slightly_off` | 8/16 (50.0%) | 11/16 (68.8%) |
| `box_very_off` | 8/8 (100.0%) | 8/8 (100.0%) |
| `box_wrong_object` | 7/16 (43.8%) | 7/16 (43.8%) |
| `class_and_box` | 36/40 (90.0%) | 35/40 (87.5%) |
| `class_swap_cross_domain` | 16/16 (100.0%) | 16/16 (100.0%) |
| `class_swap_random` | 15/16 (93.8%) | 14/16 (87.5%) |
| `class_swap_similar` | 5/8 (62.5%) | 6/8 (75.0%) |
| `none` | 121/160 (75.6%) | 115/160 (71.9%) |

[Sample manifest](manifest.json) · [Run protocol](protocol.json) · [API journal](requests.jsonl) · [Per-box votes and routes](summary.json)
