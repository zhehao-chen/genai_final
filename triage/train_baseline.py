"""Baseline (stage 3): TF-IDF word/bigram features + Logistic Regression.

Knowledge points: L1 feature extraction and a classification baseline; L2 choosing a
hyper-parameter on the validation set (never on test).

Run:  python -m triage.train_baseline
"""
import json
import pickle

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.pipeline import make_pipeline

from .config import LABEL_TO_ID, LABELS, MODEL_DIR, REPORT_DIR, SEED
from .metrics import apply_threshold, choose_threshold
from .split import load_split

C_GRID = [0.1, 0.3, 1, 3, 10, 30, 100]


def xy(rows):
    return [r["observations"] for r in rows], np.array([LABEL_TO_ID[r["triage_label"]] for r in rows])


def build(c):
    return make_pipeline(
        # ngram (1,2) lets "versions equal" vs "new version higher" become separate features
        TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=1),
        LogisticRegression(C=c, class_weight="balanced", max_iter=5000, random_state=SEED),
    )


def main():
    x_train, y_train = xy(load_split("train"))
    x_val, y_val = xy(load_split("val"))

    print("C      val Macro F1")
    results = []
    for c in C_GRID:
        model = build(c).fit(x_train, y_train)
        f1 = f1_score(y_val, model.predict(x_val), average="macro")
        results.append((f1, -c, c, model))
        print(f"{c:<6g} {f1:.3f}")
    best_f1, _, best_c, model = max(results, key=lambda r: (r[0], r[1]))  # ties -> smaller C
    cv_file = REPORT_DIR / "cv_results.json"
    if cv_file.exists():  # prefer C chosen by grouped cross-validation (more stable than one val split)
        best_c = json.loads(cv_file.read_text())["best_tfidf_C"]
        f1_lookup = {c: f1 for f1, _, c, _ in results}
        best_f1, model = f1_lookup[best_c], build(best_c).fit(x_train, y_train)
        print(f"Using C={best_c:g} from grouped cross-validation")

    threshold, f1_thr = choose_threshold(model.predict_proba(x_val), y_val)
    cv_file = REPORT_DIR / "cv_results.json"
    if cv_file.exists():  # threshold chosen on out-of-fold predictions (324 rows) is more stable
        threshold = json.loads(cv_file.read_text())["thresholds"]["tfidf"]["threshold"]
        f1_thr = f1_score(y_val, apply_threshold(model.predict_proba(x_val), threshold), average="macro")
        print(f"Using abstain threshold {threshold} from grouped cross-validation")
    print(f"Best C={best_c} (val Macro F1 {best_f1:.3f}); abstain threshold {threshold} "
          f"(val Macro F1 with threshold {f1_thr:.3f})")

    MODEL_DIR.mkdir(exist_ok=True)
    with open(MODEL_DIR / "tfidf_lr.pkl", "wb") as f:
        pickle.dump(model, f)
    (MODEL_DIR / "tfidf_lr.json").write_text(json.dumps({
        "classifier": "tfidf", "labels": LABELS, "C": best_c, "threshold": threshold,
        "val_macro_f1": best_f1, "val_macro_f1_with_threshold": f1_thr,
        "n_features": len(model[0].vocabulary_),
        "val_pred_with_threshold": apply_threshold(model.predict_proba(x_val), threshold).tolist(),
    }, indent=2))
    print(f"Saved {MODEL_DIR / 'tfidf_lr.pkl'}")


if __name__ == "__main__":
    main()
