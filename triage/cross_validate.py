"""Grouped cross-validation on train+val to choose the classifier (L2 generalization).

Why: the val and test splits hold out ONE scenario family per class, so a single
split score depends heavily on which family happened to be held out (first run:
MLP val 0.62 vs test 0.30). Here every train+val family is held out once:
fold k holds out the k-th family of every triage direction, so each fold contains
all five labels and never shares a family with its training data.

The test split is not touched here.
Run:  python -m triage.cross_validate
"""
import json
import random
from collections import defaultdict

import numpy as np
import torch
from sklearn.metrics import f1_score

from .config import ADVICE_MIN_CONFIDENCE, LABEL_TO_ID, LABELS, MODEL_DIR, REPORT_DIR, SEED
from .embeddings import embed_texts
from .metrics import apply_threshold, choose_threshold
from .split import load_split
from .train_baseline import C_GRID, build
from .train_mlp import fit_mlp

N_FOLDS = 6
GATES = [0.0, 0.3, 0.4, 0.5, 0.6]
WRONG_ADVICE_COSTS = [1, 2, 3]   # how many correct recommendations one wrong recommendation costs


def advice_gate_table(probs, y):
    """App decision on out-of-fold predictions: advise only if the predicted direction is
    definite and its score >= gate, otherwise ask a follow-up question.
    utility = correct advice + correct questions - cost * (wrong advice + advice on insufficient evidence)."""
    insufficient = LABEL_TO_ID["insufficient_evidence"]
    pred, conf, definite = probs.argmax(1), probs.max(1), y != insufficient
    table = []
    for gate in GATES:
        advise = (pred != insufficient) & (conf >= gate)
        row = {"gate": gate,
               "correct_advice": int((advise & definite & (pred == y)).sum()),
               "wrong_advice": int((advise & definite & (pred != y)).sum()),
               "asked_definite": int((~advise & definite).sum()),
               "asked_insufficient": int((~advise & ~definite).sum()),
               "advised_insufficient": int((advise & ~definite).sum())}
        for cost in WRONG_ADVICE_COSTS:
            row[f"utility_cost{cost}"] = (row["correct_advice"] + row["asked_insufficient"]
                                          - cost * (row["wrong_advice"] + row["advised_insufficient"]))
        table.append(row)
    return table


def make_folds(rows):
    by_label = defaultdict(set)
    for r in rows:
        by_label[r["family_primary_label"]].add(r["scenario_family"])
    rng = random.Random(SEED)
    fold_of = {}
    for families in by_label.values():
        families = sorted(families)
        rng.shuffle(families)
        for i, family in enumerate(families):
            fold_of[family] = i % N_FOLDS
    return np.array([fold_of[r["scenario_family"]] for r in rows])


def main():
    rows = load_split("train") + load_split("val")
    folds = make_folds(rows)
    texts = [r["observations"] for r in rows]
    y = np.array([LABEL_TO_ID[r["triage_label"]] for r in rows])
    x_emb = torch.from_numpy(embed_texts(texts))

    scores = defaultdict(list)
    # Out-of-fold probabilities: every row is scored by a model that never saw its family.
    # The abstention threshold is chosen on these 324 rows instead of the 60-row val split.
    oof = defaultdict(lambda: np.zeros((len(rows), len(LABELS))))
    for k in range(N_FOLDS):
        tr, te = folds != k, folds == k
        for c in C_GRID:
            model = build(c).fit([t for t, m in zip(texts, tr) if m], y[tr])
            probs = model.predict_proba([t for t, m in zip(texts, te) if m])
            oof[f"tfidf_C={c:g}"][te] = probs
            scores[f"tfidf_C={c:g}"].append(f1_score(y[te], probs.argmax(1), average="macro"))
        mlp, _, _ = fit_mlp(x_emb[tr], torch.from_numpy(y[tr]), log=lambda *_: None)
        with torch.no_grad():
            probs = torch.softmax(mlp(x_emb[te]), 1).numpy()
        oof["mlp"][te] = probs
        scores["mlp"].append(f1_score(y[te], probs.argmax(1), average="macro"))
        print(f"fold {k}: {te.sum():3d} held-out rows  tfidf(C=10) {scores['tfidf_C=10'][-1]:.3f}  "
              f"mlp {scores['mlp'][-1]:.3f}")

    summary = {name: {"mean": float(np.mean(v)), "std": float(np.std(v)), "folds": [float(x) for x in v]}
               for name, v in scores.items()}
    best_tfidf = max((n for n in summary if n.startswith("tfidf")), key=lambda n: summary[n]["mean"])
    best_c = float(best_tfidf.split("=")[1])
    default = "mlp" if summary["mlp"]["mean"] > summary[best_tfidf]["mean"] else "tfidf"
    thresholds = {}
    for kind, name in (("tfidf", best_tfidf), ("mlp", "mlp")):
        t, f1_t = choose_threshold(oof[name], y)
        thresholds[kind] = {"threshold": t, "oof_macro_f1_argmax": float(f1_score(y, oof[name].argmax(1), average="macro")),
                            "oof_macro_f1_with_threshold": f1_t,
                            "oof_abstain_rate": float((oof[name].max(1) < t).mean())}
        print(f"{kind}: OOF threshold {t} -> Macro F1 {thresholds[kind]['oof_macro_f1_argmax']:.3f} "
              f"-> {f1_t:.3f}, abstains on {thresholds[kind]['oof_abstain_rate']:.0%} of rows")
    gate_table = advice_gate_table(oof[best_tfidf if default == "tfidf" else "mlp"], y)
    print(f"\nAdvice gate on out-of-fold predictions of the default classifier (app uses {ADVICE_MIN_CONFIDENCE}):")
    print("gate  correct  wrong  asked(def)  asked(insuf)  advised(insuf)  utility c=1/2/3")
    for g in gate_table:
        print(f"{g['gate']:<5} {g['correct_advice']:7d} {g['wrong_advice']:6d} {g['asked_definite']:11d} "
              f"{g['asked_insufficient']:13d} {g['advised_insufficient']:15d}  "
              + "/".join(str(g[f"utility_cost{c}"]) for c in WRONG_ADVICE_COSTS))
    result = {"n_folds": N_FOLDS, "rows": len(rows), "scores": summary,
              "best_tfidf_C": best_c, "default_classifier": default, "thresholds": thresholds,
              "advice_gate_oof": gate_table, "advice_gate_used": ADVICE_MIN_CONFIDENCE}
    REPORT_DIR.mkdir(exist_ok=True)
    (REPORT_DIR / "cv_results.json").write_text(json.dumps(result, indent=2))
    MODEL_DIR.mkdir(exist_ok=True)
    (MODEL_DIR / "default.json").write_text(json.dumps({
        "classifier": default, "selected_by": f"{N_FOLDS}-fold grouped CV Macro F1 on train+val",
        "cv_macro_f1": {"tfidf": summary[best_tfidf]["mean"], "mlp": summary["mlp"]["mean"]}}, indent=2))

    print("\nGrouped CV Macro F1 (mean ± std over folds)")
    for name, s in sorted(summary.items(), key=lambda kv: -kv[1]["mean"]):
        print(f"  {name:14s} {s['mean']:.3f} ± {s['std']:.3f}")
    print(f"Best TF-IDF C = {best_c:g}; default classifier = {default}")


if __name__ == "__main__":
    main()
