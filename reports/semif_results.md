# Experiment D: SemIf decision model in the evidence check

Stratified 20% sample per set (seed 42): validation 12 rows, test 13, handwritten 5, final 5 rows. Small samples: indicative only.

Prompt chosen on validation: **five_way** (binary 0.60, five_way 1.00, facts 0.93 balanced accuracy).

## Is there enough evidence? (balanced accuracy against the labels)

| Set | Classifier | SemIf | Classifier OR SemIf (D advises) |
|---|---|---|---|
| test (n=13) | 0.79 | 0.71 | 0.93 |
| handwritten (n=5) | 0.88 | 0.62 | 1.00 |
| final (n=5) | 0.88 | 0.62 | 0.88 |

## Copilot behaviour and answer quality (gpt-4.1-mini answers and judge)

| Set | Variant | Definite: correct direction | Definite: asked | Insufficient: commits to a direction | Cites an expected runbook |
|---|---|---|---|---|---|
| test | C+ask | 57% | 43% | 0% | 100% |
| test | D | 86% | 14% | 0% | 100% |
| test | SemIf only | 43% | 57% | 0% | 100% |
| handwritten | C+ask | 75% | 25% | 0% | 100% |
| handwritten | D | 100% | 0% | 0% | 100% |
| handwritten | SemIf only | 25% | 75% | 0% | 100% |
| final | C+ask | 75% | 25% | 0% | 100% |
| final | D | 75% | 25% | 0% | 100% |
| final | SemIf only | 25% | 75% | 0% | 100% |

* C+ask: ask when the classifier predicts insufficient_evidence. D: ask only when the classifier and SemIf both find the evidence insufficient. SemIf only: ask when SemIf finds it insufficient.
