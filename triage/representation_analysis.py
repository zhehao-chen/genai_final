"""Why TF-IDF + LR is used for triage and BGE only for retrieval (report section 6).

1. Fusion ablation: TF-IDF, BGE + LR, BGE + MLP, early fusion (concat -> LR) and late
   fusion (probability averaging) on the same 6-fold grouped CV as
   triage/cross_validate.py. The test split is not used.
2. Embedding diagnostic: how far apart does BGE put two descriptions with opposite
   conclusions ("new version fails more" vs "both versions fail equally")?

Run:  python -m triage.representation_analysis
"""
import json

import numpy as np
import torch
from scipy import sparse
from sklearn.metrics import f1_score
from sklearn.preprocessing import StandardScaler

from .config import LABEL_TO_ID, LABELS, REPORT_DIR
from .cross_validate import N_FOLDS, make_folds
from .embeddings import embed_texts
from .evaluate_classifiers import load_handwritten
from .split import load_split
from .train_baseline import build
from .train_mlp import fit_mlp


def tfidf_fitter(c):
    def fit(tx, e, yy):
        model = build(c).fit(tx, yy)
        return lambda tx2, e2: model.predict_proba(tx2)
    return fit


def bge_lr_fitter(c):
    def fit(tx, e, yy):
        scaler = StandardScaler().fit(e)
        model = build(c)[-1].fit(scaler.transform(e), yy)          # same LR settings as the baseline
        return lambda tx2, e2: model.predict_proba(scaler.transform(e2))
    return fit


def concat_fitter(c, w):
    """Early fusion: [TF-IDF (row norm 1) | w * standardized BGE] -> one LR.
    Standardized BGE has norm ~sqrt(768) ~ 28, so w ~ 0.036 gives both blocks equal norm."""
    def fit(tx, e, yy):
        pipe = build(c)
        vec, scaler = pipe[0].fit(tx), StandardScaler().fit(e)

        def feats(t, z):
            return sparse.hstack([vec.transform(t), sparse.csr_matrix(w * scaler.transform(z))]).tocsr()
        model = pipe[-1].fit(feats(tx, e), yy)
        return lambda tx2, e2: model.predict_proba(feats(tx2, e2))
    return fit


def mlp_fitter():
    def fit(tx, e, yy):
        model, _, _ = fit_mlp(torch.from_numpy(e), torch.from_numpy(yy), log=lambda *_: None)

        def predict(tx2, e2):
            with torch.no_grad():
                return torch.softmax(model(torch.from_numpy(e2)), 1).numpy()
        return predict
    return fit


def fusion_ablation():
    rows = load_split("train") + load_split("val")
    folds = make_folds(rows)
    texts = np.array([r["observations"] for r in rows], dtype=object)
    y = np.array([LABEL_TO_ID[r["triage_label"]] for r in rows])
    emb = embed_texts(list(texts))
    hand = load_handwritten()
    hand_texts = [r["observations"] for r in hand]
    hand_y = np.array([LABEL_TO_ID[r["triage_label"]] for r in hand])
    hand_emb = embed_texts(hand_texts)

    def run(fitter):
        oof, per_fold = np.zeros((len(rows), len(LABELS))), []
        for k in range(N_FOLDS):
            tr, te = folds != k, folds == k
            predict = fitter(list(texts[tr]), emb[tr], y[tr])
            oof[te] = predict(list(texts[te]), emb[te])
            per_fold.append(f1_score(y[te], oof[te].argmax(1), average="macro"))
        # Secondary signal: refit on all train+val, score the handwritten cases once.
        hand_probs = fitter(list(texts), emb, y)(hand_texts, hand_emb)
        return {"oof": oof, "folds": np.array(per_fold), "hand": hand_probs}

    def row(name, group, r, base):
        d = r["folds"] - base["folds"] if base is not None else np.zeros(N_FOLDS)
        return {"name": name, "group": group,
                "cv_mean": float(r["folds"].mean()), "cv_std": float(r["folds"].std()),
                "pooled_oof_macro_f1": float(f1_score(y, r["oof"].argmax(1), average="macro")),
                "handwritten_macro_f1": float(f1_score(hand_y, r["hand"].argmax(1), average="macro")),
                "delta_vs_tfidf": float(d.mean()), "wins": int((d > 1e-9).sum()), "losses": int((d < -1e-9).sum())}

    best_c = json.loads((REPORT_DIR / "cv_results.json").read_text())["best_tfidf_C"]
    out, runs = [], {}
    runs["tfidf"] = base = run(tfidf_fitter(best_c))
    out.append(row(f"TF-IDF + LR (C={best_c:g}, default)", "single", base, None))
    for c in (0.01, 0.1, 1):
        runs[f"bge_lr_{c}"] = run(bge_lr_fitter(c))
        out.append(row(f"BGE + LR (C={c:g})", "single", runs[f"bge_lr_{c}"], base))
    runs["mlp"] = run(mlp_fitter())
    out.append(row("BGE + MLP (main model)", "single", runs["mlp"], base))
    for c in (10, 30, 100):
        for w in (0.01, 0.036, 0.1, 0.3):
            out.append(row(f"concat -> LR (C={c:g}, w={w})", "early fusion", run(concat_fitter(c, w)), base))
    best_bge = max((k for k in runs if k.startswith("bge_lr")), key=lambda k: runs[k]["folds"].mean())
    for other, label in ((best_bge, "BGE + LR"), ("mlp", "BGE + MLP")):
        for a in (0.5, 0.7, 0.9):
            mix = {"oof": a * base["oof"] + (1 - a) * runs[other]["oof"],
                   "hand": a * base["hand"] + (1 - a) * runs[other]["hand"]}
            mix["folds"] = np.array([f1_score(y[folds == k], mix["oof"][folds == k].argmax(1), average="macro")
                                     for k in range(N_FOLDS)])
            out.append(row(f"{a:g} x TF-IDF + {1 - a:.1g} x {label}", "late fusion", mix, base))
    return out


def embedding_diagnostic():
    alert = ("Export failure rate rose from 1% to 15% starting 14:05. "
             "Worker release v2.31 was deployed at 14:00. ")
    texts = {
        "new_version_worse": alert + "Broken down by version, v2.31 workers fail at 30% while v2.30 workers stay at 1%.",
        "versions_equal": alert + "Both v2.30 and v2.31 workers fail at similar rates (15% vs 14%).",
        "new_version_worse_reworded": alert + "Failures are concentrated on v2.31; v2.30 pods look healthy.",
    }
    vectors = dict(zip(texts, embed_texts(list(texts.values()))))
    pairs = [("new_version_worse", "versions_equal"), ("new_version_worse", "new_version_worse_reworded"),
             ("versions_equal", "new_version_worse_reworded")]
    rows = load_split("train") + load_split("val")
    emb = embed_texts([r["observations"] for r in rows])
    y = np.array([LABEL_TO_ID[r["triage_label"]] for r in rows])
    sim = emb @ emb.T
    same, off = y[:, None] == y[None, :], ~np.eye(len(y), dtype=bool)
    return {"texts": texts,
            "pair_cosine": {f"{a} vs {b}": float(vectors[a] @ vectors[b]) for a, b in pairs},
            "mean_cosine_same_label": float(sim[same & off].mean()),
            "mean_cosine_different_label": float(sim[~same].mean()),
            "min_cosine": float(sim[off].min())}


def to_markdown(res):
    lines = ["# Representation analysis: TF-IDF vs BGE for triage", "",
             "## 1. Fusion ablation (6-fold grouped CV on train+val, Macro F1)", "",
             "| Model | Group | CV mean ± std | Pooled OOF | Δ vs TF-IDF | Folds won / lost | Handwritten (seen) |",
             "|---|---|---|---|---|---|---|"]
    for r in res["fusion"]:
        lines.append(f"| {r['name']} | {r['group']} | {r['cv_mean']:.3f} ± {r['cv_std']:.3f} | "
                     f"{r['pooled_oof_macro_f1']:.3f} | {r['delta_vs_tfidf']:+.3f} | {r['wins']} / {r['losses']} | "
                     f"{r['handwritten_macro_f1']:.3f} |")
    d = res["embedding"]
    lines += ["", "## 2. BGE cosine similarity", ""]
    lines += [f"* {pair}: **{v:.3f}**" for pair, v in d["pair_cosine"].items()]
    lines += [f"* train+val snapshots: mean cosine same label {d['mean_cosine_same_label']:.3f}, "
              f"different label {d['mean_cosine_different_label']:.3f}, minimum {d['min_cosine']:.3f}"]
    return "\n".join(lines) + "\n"


def main():
    res = {"fusion": fusion_ablation(), "embedding": embedding_diagnostic()}
    (REPORT_DIR / "representation_analysis.json").write_text(json.dumps(res, indent=2))
    md = to_markdown(res)
    (REPORT_DIR / "representation_analysis.md").write_text(md)
    print(md)


if __name__ == "__main__":
    main()
