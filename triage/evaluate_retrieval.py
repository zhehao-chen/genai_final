"""Retrieval experiment: does the classifier put the right runbook in the Top-3? (B vs C)

B = plain BGE + FAISS RAG over the whole library (alpha = 0).
C = the same BGE model, index and query; only the ranking is adjusted by the TF-IDF + LR
    probabilities (see triage/retrieval.py). alpha is chosen on VALIDATION, then the test
    split and the handwritten cases are scored once.

Metrics per snapshot: hit@3 (an expected runbook is in the Top-3), hit@1 and reciprocal rank.
Reported on snapshots with a definite label (the ones that get advice), separately on
insufficient_evidence snapshots (expected: GEN-01), and on definite snapshots where the
classifier was WRONG (does soft weighting still keep the right runbook?).

Run:  python -m triage.evaluate_retrieval
"""
import json

import numpy as np

from .classifier import load_classifier
from .config import LABELS, REPORT_DIR
from .evaluate_classifiers import load_handwritten
from .metrics import apply_threshold
from .config import RERANK_MIN_CONFIDENCE
from .retrieval import RETRIEVAL_CONFIG, RunbookIndex
from .split import load_split

ALPHAS = [0.0, 0.05, 0.1, 0.2, 0.3, 0.5, 1.0]


def ranks(rows, index, probs, alpha):
    """1-based rank of the first expected runbook in the full ranking of all runbooks."""
    out = []
    for row, p in zip(rows, probs):
        hits = index.search(row["observations"], top_k=len(index.titles), class_probs=p, alpha=alpha)
        ids = [h.runbook_id for h in hits]
        out.append(min(ids.index(r) + 1 for r in row["expected_runbook_ids"]))
    return np.array(out)


def summarize(rank_array, mask):
    r = rank_array[mask]
    if len(r) == 0:
        return None
    return {"n": int(len(r)), "hit@1": float((r <= 1).mean()), "hit@3": float((r <= 3).mean()),
            "mrr": float((1 / r).mean())}


def evaluate(rows, index, clf, alpha):
    probs = clf.predict_proba([r["observations"] for r in rows])
    pred = [LABELS[i] for i in apply_threshold(probs, clf.threshold)]
    definite = np.array([r["triage_label"] != "insufficient_evidence" for r in rows])
    wrong = definite & np.array([p != r["triage_label"] for p, r in zip(pred, rows)])
    result = {}
    for name, a in (("B", 0.0), ("C", alpha)):
        rk = ranks(rows, index, probs, a)
        result[name] = {"definite": summarize(rk, definite), "insufficient": summarize(rk, ~definite),
                        "definite_classifier_wrong": summarize(rk, wrong)}
    return result


def fmt(s, key):
    return "n/a" if s is None else f"{s[key]:.2f}"


def main():
    index, clf = RunbookIndex(), load_classifier("tfidf")
    val = load_split("val")
    val_probs = clf.predict_proba([r["observations"] for r in val])
    definite = np.array([r["triage_label"] != "insufficient_evidence" for r in val])

    print("alpha  val hit@3 (definite)  val MRR")
    grid = []
    for alpha in ALPHAS:
        s = summarize(ranks(val, index, val_probs, alpha), definite)
        grid.append({"alpha": alpha, **s})
        print(f"{alpha:<6g} {s['hit@3']:.3f}                 {s['mrr']:.3f}")
    best = max(grid, key=lambda g: (round(g["hit@3"], 6), round(g["mrr"], 6), -g["alpha"]))
    config = {"alpha": best["alpha"], "min_confidence": RERANK_MIN_CONFIDENCE,
              "selected_by": "validation hit@3 on definite snapshots (ties: MRR, then smaller alpha)",
              "validation_grid": grid}
    RETRIEVAL_CONFIG.write_text(json.dumps(config, indent=2))
    print(f"Chosen alpha = {best['alpha']:g}")

    results = {"alpha": best["alpha"], "validation_grid": grid,
               "test": evaluate(load_split("test"), index, clf, best["alpha"]),
               "handwritten": evaluate(load_handwritten(), index, clf, best["alpha"])}
    (REPORT_DIR / "retrieval_results.json").write_text(json.dumps(results, indent=2))

    lines = ["# Retrieval results: plain BGE RAG (B) vs classifier-guided BGE RAG (C)", "",
             f"Same BGE model, FAISS index and query; C adds alpha * P(direction) with alpha = {best['alpha']:g} "
             f"(chosen on validation) when the top class probability is >= {RERANK_MIN_CONFIDENCE}.", "",
             "| Set | Subset | n | B hit@3 | C hit@3 | B hit@1 | C hit@1 | B MRR | C MRR |",
             "|---|---|---|---|---|---|---|---|---|"]
    for ds in ("test", "handwritten"):
        for subset, name in (("definite", "definite label"), ("insufficient", "insufficient (GEN-01)"),
                             ("definite_classifier_wrong", "definite, classifier wrong")):
            b, c = results[ds]["B"][subset], results[ds]["C"][subset]
            n = 0 if b is None else b["n"]
            lines.append(f"| {ds} | {name} | {n} | {fmt(b, 'hit@3')} | **{fmt(c, 'hit@3')}** | {fmt(b, 'hit@1')} | "
                         f"{fmt(c, 'hit@1')} | {fmt(b, 'mrr')} | {fmt(c, 'mrr')} |")
    (REPORT_DIR / "retrieval_results.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
