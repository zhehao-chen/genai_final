# Final test on fresh cases (20 cases, 4 per label, scored once)

Share of each set's 1-2-grams already in the TF-IDF vocabulary: test (templates) 88%, handwritten 48%, final 46%.

## Classifiers

| Classifier | Accuracy | Macro F1 | Recall deploy | Recall capacity | Recall dependency | Recall config | Recall insufficient | insufficient→definite |
|---|---|---|---|---|---|---|---|---|
| tfidf | 0.60 | **0.60** | 0.25 | 0.75 | 0.50 | 0.50 | 1.00 | 0.00 |
| mlp | 0.65 | **0.63** | 0.25 | 0.75 | 0.75 | 1.00 | 0.50 | 0.50 |

## Retrieval: plain BGE RAG (B) vs classifier-guided (C)

| Subset | n | B hit@3 | C hit@3 | B MRR | C MRR |
|---|---|---|---|---|---|
| definite label | 16 | 0.88 | **0.88** | 0.81 | 0.74 |
| insufficient (GEN-01) | 4 | 0.75 | **0.75** | 0.67 | 0.79 |
| definite, classifier wrong | 8 | 0.88 | **0.88** | 0.78 | 0.66 |

## Answer quality (`gpt-4.1-mini`; the judge does not see the label)

| System | Definite: correct direction | Wrong direction | No direction | Cites an expected runbook | Insufficient: commits to a direction | Missing-info specificity (1-5) |
|---|---|---|---|---|---|---|
| A | 94% | 6% | 0% | 0% | 100% | 4.25 |
| B | 100% | 0% | 0% | 88% | 75% | 5.00 |
| C | 100% | 0% | 0% | 88% | 75% | 4.75 |
| C+ask | 62% | 0% | 38% | 90% | 0% | 2.50 |
| C+ask@0.5 | 19% | 0% | 81% | 100% | 0% | 2.50 |

## TF-IDF predictions

| Case | Label | Prediction (score) |
|---|---|---|
| final-01 | deploy | ✗ insufficient (0.94) |
| final-02 | deploy | ✗ insufficient (0.58) |
| final-03 | deploy | ✗ dependency (0.32) |
| final-04 | deploy | ✓ deploy (0.77) |
| final-05 | capacity | ✓ capacity (0.38) |
| final-06 | capacity | ✗ insufficient (0.64) |
| final-07 | capacity | ✓ capacity (0.35) |
| final-08 | capacity | ✓ capacity (0.55) |
| final-09 | dependency | ✗ insufficient (0.33) |
| final-10 | dependency | ✓ dependency (0.44) |
| final-11 | dependency | ✓ dependency (0.47) |
| final-12 | dependency | ✗ insufficient (0.63) |
| final-13 | config | ✓ config (0.47) |
| final-14 | config | ✗ dependency (0.34) |
| final-15 | config | ✗ insufficient (0.88) |
| final-16 | config | ✓ config (0.63) |
| final-17 | insufficient | ✓ insufficient (0.61) |
| final-18 | insufficient | ✓ insufficient (0.94) |
| final-19 | insufficient | ✓ insufficient (0.61) |
| final-20 | insufficient | ✓ insufficient (0.49) |
