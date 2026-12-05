# gpt-6-luna on VisVerify-Bench

Paired detection pilot with 24/24 dev pairs and 96/96 test pairs.
Both questions shared the same crop and class definition in one Decisions API request per sample.
The test sample is balanced by design. Its error rate does not estimate error prevalence in a production dataset.

## Held-out results at a 0.50 defect threshold

| Prompt | Accuracy | Defect recall | False alarms on correct boxes |
| --- | ---: | ---: | ---: |
| baseline | 62/96 (64.6%) | 23/48 (47.9%) | 9/48 (18.8%) |
| criteria | 67/96 (69.8%) | 32/48 (66.7%) | 13/48 (27.1%) |

The criteria prompt changed accuracy by **+5.2 percentage points** (paired stratified bootstrap 95% CI -2.1 to +12.5). It corrected 11 baseline decisions and reversed 6 correct baseline decisions.
The interval includes zero, so this pilot does not establish an accuracy improvement.

## Accuracy by benchmark label

| Benchmark label | Baseline | Criteria |
| --- | ---: | ---: |
| `box_background` | 6/8 (75.0%) | 8/8 (100.0%) |
| `box_off` | 2/6 (33.3%) | 2/6 (33.3%) |
| `box_slightly_off` | 1/5 (20.0%) | 3/5 (60.0%) |
| `box_very_off` | 0/5 (0.0%) | 3/5 (60.0%) |
| `box_wrong_object` | 4/8 (50.0%) | 4/8 (50.0%) |
| `class_swap_cross_domain` | 6/6 (100.0%) | 6/6 (100.0%) |
| `class_swap_random` | 2/5 (40.0%) | 4/5 (80.0%) |
| `class_swap_similar` | 2/5 (40.0%) | 2/5 (40.0%) |
| `none` | 39/48 (81.2%) | 35/48 (72.9%) |

## Review routing

The common pass threshold from dev was `0.00`. The defect threshold was `0.80`.

| Prompt | Auto-pass | Auto-flag | Bad boxes passed | Good boxes flagged | Needs review | Failed |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| baseline | 0/96 (0.0%) | 23/96 (24.0%) | 0 | 5 | 73/96 (76.0%) | 0 |
| criteria | 0/96 (0.0%) | 33/96 (34.4%) | 0 | 6 | 63/96 (65.6%) | 0 |

## Requests and cost

120 requests were attempted; 0 returned at least one unusable answer. The API reported 78,911 input tokens, equivalent to **$0.0079** at standard list price. 0 attempted requests lacked usage metadata.

The [manifest](manifest.json) records the sample IDs and image hashes. The [protocol](protocol.json) contains both verbatim prompts. Raw outcomes are in [dev.jsonl](dev.jsonl) and [test.jsonl](test.jsonl).
