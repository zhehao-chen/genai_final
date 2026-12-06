"""One-time final test on fresh cases (data/final_test.jsonl).

The 20 cases (4 per label, varied formats: Slack, pager, status page, notes, summaries) were
written after the system was frozen and committed before any model was run on them. They are
unseen, but not independent: the same assistant wrote the generator.

Runs, on these cases only: both classifiers, retrieval B vs C, and the A/B/C answer experiment
(answers cached in reports/answers.jsonl under the "final/" prefix). Also reports how much of
each set's wording the TF-IDF vocabulary already knows.
Run once:  python -m triage.evaluate_final
"""
import json

import numpy as np

from . import evaluate_answers as answers
from .classifier import load_classifier
from .config import DATA_DIR, LABEL_TO_ID, LABELS, REPORT_DIR
from .evaluate_classifiers import load_handwritten
from .evaluate_retrieval import evaluate as evaluate_retrieval
from .llm import backend
from .metrics import apply_threshold, report
from .retrieval import RunbookIndex, load_retrieval_config
from .split import load_split

FINAL_FILE = DATA_DIR / "final_test.jsonl"
SHORT = {"deployment_regression": "deploy", "capacity_saturation": "capacity", "dependency_failure": "dependency",
         "configuration_issue": "config", "insufficient_evidence": "insufficient"}


def load_final():
    with open(FINAL_FILE, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def known_ngram_share(rows, tfidf):
    """Mean share of a description's 1-2-grams that are in the TF-IDF training vocabulary."""
    analyzer, vocab = tfidf.pipeline[0].build_analyzer(), tfidf.pipeline[0].vocabulary_
    shares = [np.mean([g in vocab for g in analyzer(r["observations"])]) for r in rows]
    return float(np.mean(shares))


def main():
    provider, model = backend()
    if provider == "ollama":
        raise SystemExit("Set OPENAI_API_KEY or OPENROUTER_API_KEY for the answer experiment.")
    rows = load_final()
    tfidf, mlp = load_classifier("tfidf"), load_classifier("mlp")
    index, config = RunbookIndex(), load_retrieval_config()
    y = [LABEL_TO_ID[r["triage_label"]] for r in rows]

    # 1. Classifiers
    classifiers, predictions = {}, {}
    for clf in (tfidf, mlp):
        probs = clf.predict_proba([r["observations"] for r in rows])
        pred = apply_threshold(probs, clf.threshold)
        classifiers[clf.name] = report(y, pred)
        predictions[clf.name] = [{"incident_id": r["incident_id"], "label": r["triage_label"], "pred": LABELS[p],
                                  "score": round(float(probs[i].max()), 2)} for i, (r, p) in enumerate(zip(rows, pred))]

    # 2. Retrieval B vs C (same index and query; C re-ranks with the TF-IDF scores)
    retrieval = evaluate_retrieval(rows, index, tfidf, config["alpha"])

    # 3. Answer quality A / B / C / C+ask with the same LLM and judge
    items = answers.prepare("final", rows, tfidf, index, config)
    cache = answers.load_cache()
    for item in items:
        answers.run_item(item, index, cache)
    records = answers.collect(items, cache)
    answer_summary = {s: answers.summarize([r for r in records if r["system"] == s]) for s in answers.SYSTEMS}

    # 4. Wording shift
    vocabulary = {"test (templates)": known_ngram_share(load_split("test"), tfidf),
                  "handwritten": known_ngram_share(load_handwritten(), tfidf),
                  "final": known_ngram_share(rows, tfidf)}

    result = {"backend": {"provider": provider, "model": model}, "n": len(rows), "classifiers": classifiers,
              "predictions": predictions, "retrieval": retrieval, "answers": answer_summary,
              "known_ngram_share": vocabulary, "answer_records": records}
    (REPORT_DIR / "final_results.json").write_text(json.dumps(result, indent=2))

    fmt = answers.fmt
    lines = ["# Final test on fresh cases (20 cases, 4 per label, scored once)", "",
             "Share of each set's 1-2-grams already in the TF-IDF vocabulary: "
             + ", ".join(f"{k} {v:.0%}" for k, v in vocabulary.items()) + ".", "",
             "## Classifiers", "",
             "| Classifier | Accuracy | Macro F1 | " + " | ".join(f"Recall {SHORT[l]}" for l in LABELS)
             + " | insufficient→definite |", "|" + "---|" * (4 + len(LABELS))]
    for name, r in classifiers.items():
        lines.append(f"| {name} | {r['accuracy']:.2f} | **{r['macro_f1']:.2f}** | "
                     + " | ".join(f"{r['recall'][l]:.2f}" for l in LABELS)
                     + f" | {r['insufficient_called_definite']:.2f} |")
    lines += ["", "## Retrieval: plain BGE RAG (B) vs classifier-guided (C)", "",
              "| Subset | n | B hit@3 | C hit@3 | B MRR | C MRR |", "|---|---|---|---|---|---|"]
    for subset, name in (("definite", "definite label"), ("insufficient", "insufficient (GEN-01)"),
                         ("definite_classifier_wrong", "definite, classifier wrong")):
        b, c = retrieval["B"][subset], retrieval["C"][subset]
        if b:
            lines.append(f"| {name} | {b['n']} | {b['hit@3']:.2f} | **{c['hit@3']:.2f}** | {b['mrr']:.2f} | {c['mrr']:.2f} |")
    lines += ["", f"## Answer quality (`{model}`; the judge does not see the label)", "",
              "| System | Definite: correct direction | Wrong direction | No direction | Cites an expected runbook | "
              "Insufficient: commits to a direction | Missing-info specificity (1-5) |", "|---|---|---|---|---|---|---|"]
    for s, m in answer_summary.items():
        lines.append(f"| {s} | {fmt(m['direction_correct'])} | {fmt(m['direction_wrong'])} | {fmt(m['direction_none'])} | "
                     f"{fmt(m['cites_expected_runbook'])} | {fmt(m['insufficient_commits'])} | "
                     f"{fmt(m['missing_info_specific'], False)} |")
    lines += ["", "## TF-IDF predictions", "", "| Case | Label | Prediction (score) |", "|---|---|---|"]
    lines += [f"| {p['incident_id']} | {SHORT[p['label']]} | {'✓' if p['pred'] == p['label'] else '✗'} "
              f"{SHORT[p['pred']]} ({p['score']}) |" for p in predictions["tfidf"]]
    (REPORT_DIR / "final_results.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
