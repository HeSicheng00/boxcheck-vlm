# Gemini Decision 1 on VisVerify-Bench

Paired detection pilot with 24/24 dev pairs and 96/96 test pairs.
Both questions shared the same crop and class definition in one Gemini Decisions API request per sample.
The test sample is balanced by design. Its error rate does not estimate error prevalence in a production dataset.

## Held-out results at a 0.50 defect threshold

| Prompt | Accuracy | Defect recall | False alarms on correct boxes |
| --- | ---: | ---: | ---: |
| baseline | 73/96 (76.0%) | 30/48 (62.5%) | 5/48 (10.4%) |
| criteria | 72/96 (75.0%) | 27/48 (56.2%) | 3/48 (6.2%) |

The criteria prompt changed accuracy by **-1.0 percentage points** (paired stratified bootstrap 95% CI -5.2 to +3.1). It corrected 2 baseline decisions and reversed 3 correct baseline decisions.
The interval includes zero, so this pilot does not establish an accuracy improvement.

## Accuracy by benchmark label

| Benchmark label | Baseline | Criteria |
| --- | ---: | ---: |
| `box_background` | 8/8 (100.0%) | 8/8 (100.0%) |
| `box_off` | 1/6 (16.7%) | 1/6 (16.7%) |
| `box_slightly_off` | 1/5 (20.0%) | 1/5 (20.0%) |
| `box_very_off` | 2/5 (40.0%) | 1/5 (20.0%) |
| `box_wrong_object` | 4/8 (50.0%) | 3/8 (37.5%) |
| `class_swap_cross_domain` | 6/6 (100.0%) | 6/6 (100.0%) |
| `class_swap_random` | 5/5 (100.0%) | 4/5 (80.0%) |
| `class_swap_similar` | 3/5 (60.0%) | 3/5 (60.0%) |
| `none` | 43/48 (89.6%) | 45/48 (93.8%) |

## Review routing

The common pass threshold from dev was `0.10`. The defect threshold was `0.80`.

| Prompt | Auto-pass | Auto-flag | Bad boxes passed | Good boxes flagged | Needs review | Failed |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| baseline | 0/96 (0.0%) | 14/96 (14.6%) | 0 | 1 | 82/96 (85.4%) | 0 |
| criteria | 1/96 (1.0%) | 17/96 (17.7%) | 0 | 2 | 78/96 (81.2%) | 0 |

## Requests and cost

120 requests were attempted; 0 returned at least one unusable answer. The API reported 164,437 input tokens, equivalent to **$0.0164** at standard list price. 0 attempted requests lacked usage metadata.

The [manifest](manifest.json) records the sample IDs and image hashes. The [protocol](protocol.json) contains both verbatim prompts. Raw outcomes are in [dev.jsonl](dev.jsonl) and [test.jsonl](test.jsonl).
