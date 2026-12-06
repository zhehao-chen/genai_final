# Classifier results

Default classifier for the app: **TF-IDF + LR** (selected by 6-fold grouped CV Macro F1 on train+val).

| Classifier | Set | n | Accuracy | Macro F1 | Recall deploy | Recall capacity | Recall dependency | Recall config | Recall insufficient | insufficient→definite | definite→insufficient |
|---|---|---|---|---|---|---|---|---|---|---|---|
| TF-IDF + LR | val | 60 | 0.83 | **0.74** | 1.00 | 0.40 | 0.29 | 1.00 | 0.94 | 0.06 | 0.15 |
| TF-IDF + LR | test | 60 | 0.82 | **0.73** | 0.50 | 1.00 | 1.00 | 0.12 | 1.00 | 0.00 | 0.26 |
| TF-IDF + LR | handwritten | 24 | 0.88 | **0.87** | 0.75 | 0.67 | 1.00 | 0.80 | 1.00 | 0.00 | 0.17 |
| BGE + MLP | val | 60 | 0.85 | **0.78** | 1.00 | 1.00 | 0.29 | 0.78 | 0.94 | 0.06 | 0.12 |
| BGE + MLP | test | 60 | 0.72 | **0.62** | 0.88 | 1.00 | 0.62 | 0.00 | 0.83 | 0.17 | 0.06 |
| BGE + MLP | handwritten | 24 | 0.71 | **0.70** | 0.50 | 1.00 | 0.50 | 0.80 | 0.83 | 0.17 | 0.11 |

* insufficient→definite: share of insufficient_evidence snapshots that were pushed to a definite direction.
* definite→insufficient: share of snapshots with enough evidence where the system would ask a follow-up instead.

## App decision with the default classifier: advise vs ask (tested gate = top score >= 0.5)

| Set | Gate | Definite: correct advice | Definite: wrong advice | Definite: asked | Insufficient: asked | Insufficient: advised |
|---|---|---|---|---|---|---|
| val | 0 | 18/26 | 4/26 | 4/26 | 32/34 | 2/34 |
| val | 0.5 | 12/26 | 3/26 | 11/26 | 32/34 | 2/34 |
| test | 0 | 20/31 | 3/31 | 8/31 | 29/29 | 0/29 |
| test | 0.5 | 18/31 | 1/31 | 12/31 | 29/29 | 0/29 |
| handwritten | 0 | 15/18 | 0/18 | 3/18 | 6/6 | 0/6 |
| handwritten | 0.5 | 10/18 | 0/18 | 8/18 | 6/6 | 0/6 |

![training curves](figures/mlp_training_curves.png)

![test confusion](figures/confusion_test.png)

![handwritten confusion](figures/confusion_handwritten.png)
