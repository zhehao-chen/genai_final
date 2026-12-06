"""Experiment D: the SemIf decision model as a second opinion in the evidence check.

1. Prompt selection on VALIDATION: each way of asking (triage/semif.py PROMPTS) is scored by the
   balanced accuracy of "enough evidence vs not" against the labels; the best is saved to
   models/semif.json.
2. Test, handwritten and fresh final cases, scored once with the chosen prompt:
     C+ask       classifier only: ask when it predicts insufficient_evidence (deployed before D)
     D           classifier AND SemIf: ask only when both find the evidence insufficient
     SemIf only  ask when SemIf finds the evidence insufficient
3. Answer quality from the cached answers (triage/evaluate_answers.py): advising uses system C's
   answer, asking uses the follow-up question; only missing grades call the judge.

SemIf decisions are cached in reports/semif_decisions.jsonl. Needs the SemIf server
(semif_server.py) and, for missing grades, an API key.
Run:  python -m triage.evaluate_semif                 (all rows)
      python -m triage.evaluate_semif --fraction 0.2  (stratified 20% sample per set, seed 42)
"""
import argparse
import json
import random
import threading
from collections import defaultdict

import numpy as np

from . import evaluate_answers as answers
from . import semif
from .classifier import load_classifier
from .config import LABELS, REPORT_DIR, SEED
from .evaluate_classifiers import load_handwritten
from .evaluate_final import load_final
from .metrics import apply_threshold
from .retrieval import RunbookIndex, load_retrieval_config
from .split import load_split

CACHE_FILE = REPORT_DIR / "semif_decisions.jsonl"
VARIANTS = ["C+ask", "D", "SemIf only"]
_lock = threading.Lock()


def load_cache():
    cache = {}
    if CACHE_FILE.exists():
        for line in CACHE_FILE.read_text(encoding="utf-8").splitlines():
            record = json.loads(line)
            cache[(record["key"], record["prompt"])] = record
    return cache


def semif_decisions(dataset, rows, prompt, cache):
    out = []
    for r in rows:
        key = f"{dataset}/{r['incident_id']}/{r.get('snapshot_minute')}"
        if (key, prompt) not in cache:
            record = {"key": key, "prompt": prompt, **semif.decide(r["observations"], prompt)}
            with _lock:
                cache[(key, prompt)] = record
                with CACHE_FILE.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(record) + "\n")
        out.append(cache[(key, prompt)])
    return out


def stratified_sample(rows, fraction, seed=SEED):
    """Keep `fraction` of the rows of every label (at least one), in their original order."""
    if fraction >= 1:
        return rows
    groups = defaultdict(list)
    for i, r in enumerate(rows):
        groups[r["triage_label"]].append(i)
    rng, keep = random.Random(seed), set()
    for label in sorted(groups):
        keep.update(rng.sample(groups[label], max(1, round(fraction * len(groups[label])))))
    return [r for i, r in enumerate(rows) if i in keep]


def binary_metrics(enough_true, enough_pred):
    t, p = np.asarray(enough_true), np.asarray(enough_pred)
    recall_enough = float((p[t]).mean()) if t.any() else None
    recall_not = float((~p[~t]).mean()) if (~t).any() else None
    return {"n_enough": int(t.sum()), "n_not": int((~t).sum()), "recall_enough": recall_enough,
            "recall_not_enough": recall_not,
            "balanced_accuracy": float(np.mean([x for x in (recall_enough, recall_not) if x is not None]))}


def select_prompt(cache, fraction):
    val = stratified_sample(load_split("val"), fraction)
    print(f"  validation rows: {len(val)}")
    truth = [r["triage_label"] != "insufficient_evidence" for r in val]
    scores = {}
    for name in semif.PROMPTS:
        decisions = semif_decisions("val", val, name, cache)
        scores[name] = binary_metrics(truth, [d["choice"] == "enough" for d in decisions])
        print(f"  {name:9s} val balanced accuracy {scores[name]['balanced_accuracy']:.3f} "
              f"(recall enough {scores[name]['recall_enough']:.2f}, not enough {scores[name]['recall_not_enough']:.2f})")
    best = max(scores, key=lambda n: scores[n]["balanced_accuracy"])
    semif.CONFIG_FILE.write_text(json.dumps({"prompt": best, "selected_by": "validation balanced accuracy",
                                             "validation": scores}, indent=2))
    return best, scores


def evaluate_dataset(dataset, rows, prompt, clf, index, config, cache, answer_cache):
    probs = clf.predict_proba([r["observations"] for r in rows])
    classifier_enough = [LABELS[i] != "insufficient_evidence" for i in apply_threshold(probs, clf.threshold)]
    semif_enough = [d["choice"] == "enough" for d in semif_decisions(dataset, rows, prompt, cache)]
    truth = [r["triage_label"] != "insufficient_evidence" for r in rows]
    advise = {"C+ask": classifier_enough,
              "D": [c or s for c, s in zip(classifier_enough, semif_enough)],
              "SemIf only": semif_enough}
    decision = {"classifier": binary_metrics(truth, classifier_enough), "SemIf": binary_metrics(truth, semif_enough),
                "D": binary_metrics(truth, advise["D"])}

    # Answer quality: advise -> system C's cached answer; ask -> the follow-up question
    items = answers.prepare(dataset, rows, clf, index, config)
    records = {v: [] for v in VARIANTS}
    for item, *flags in zip(items, *(advise[v] for v in VARIANTS)):
        for variant, advised in zip(VARIANTS, flags):
            if advised:
                src_key, text, hits = (item["key"], "C", "judge"), \
                    answer_cache[(item["key"], "C", "answer")]["text"], item["hits"]["C"]
            else:
                src_key, text, hits = (item["key"], "C+ask", "judge"), f"Follow-up question: {item['followup']}", []
                if src_key not in answer_cache:   # question not graded yet (only SemIf asks here)
                    answers.save(answer_cache, {"key": item["key"], "system": "C+ask", "kind": "judge",
                                                **answers.judge(item["row"]["observations"], [], text, index)})
            grade = answer_cache[src_key]
            cited, unsupported = answers.check_citations(text, [h["runbook_id"] for h in hits])
            records[variant].append({
                "label": item["row"]["triage_label"], "expected": item["row"]["expected_runbook_ids"],
                "asked": not advised, "cited": cited, "unsupported": unsupported,
                "direction": grade["direction"] if advised else "none",
                **{k: grade.get(k) for k in ("actionable", "grounded", "missing_info_specific")}})
    return {"decision": decision, "answers": {v: answers.summarize(records[v]) for v in VARIANTS}}


def main():
    if not semif.available():
        raise SystemExit("Start the SemIf server first: ~/Desktop/SemIf-OpenJev/.venv/bin/python semif_server.py")
    parser = argparse.ArgumentParser()
    parser.add_argument("--fraction", type=float, default=1.0, help="stratified share of each set to use")
    fraction = parser.parse_args().fraction
    cache = load_cache()
    print("Prompt selection on validation:")
    prompt, val_scores = select_prompt(cache, fraction)
    print(f"Chosen prompt: {prompt}")

    clf, index, config = load_classifier(), RunbookIndex(), load_retrieval_config()
    answer_cache = answers.load_cache()
    datasets = {ds: stratified_sample(rows, fraction) for ds, rows in
                (("test", load_split("test")), ("handwritten", load_handwritten()), ("final", load_final()))}
    sizes = {ds: len(rows) for ds, rows in datasets.items()}
    print("Evaluation rows:", sizes)
    results = {"prompt": prompt, "fraction": fraction, "sizes": sizes, "validation": val_scores,
               "datasets": {ds: evaluate_dataset(ds, rows, prompt, clf, index, config, cache, answer_cache)
                            for ds, rows in datasets.items()}}
    (REPORT_DIR / "semif_results.json").write_text(json.dumps(results, indent=2))

    fmt = answers.fmt
    sample_note = (f"Stratified {fraction:.0%} sample per set (seed {SEED}): validation "
                   f"{val_scores[prompt]['n_enough'] + val_scores[prompt]['n_not']} rows, "
                   + ", ".join(f"{ds} {n}" for ds, n in sizes.items()) + " rows. Small samples: indicative only.")
    lines = ["# Experiment D: SemIf decision model in the evidence check", "",
             sample_note if fraction < 1 else "All rows of each set.", "",
             f"Prompt chosen on validation: **{prompt}** "
             + "(" + ", ".join(f"{n} {s['balanced_accuracy']:.2f}" for n, s in val_scores.items())
             + " balanced accuracy).", "",
             "## Is there enough evidence? (balanced accuracy against the labels)", "",
             "| Set | Classifier | SemIf | Classifier OR SemIf (D advises) |", "|---|---|---|---|"]
    for ds, res in results["datasets"].items():
        d = res["decision"]
        lines.append(f"| {ds} (n={sizes[ds]}) | {d['classifier']['balanced_accuracy']:.2f} | {d['SemIf']['balanced_accuracy']:.2f} | "
                     f"{d['D']['balanced_accuracy']:.2f} |")
    lines += ["", "## Copilot behaviour and answer quality (gpt-4.1-mini answers and judge)", "",
              "| Set | Variant | Definite: correct direction | Definite: asked | Insufficient: commits to a direction | "
              "Cites an expected runbook |", "|---|---|---|---|---|---|"]
    for ds, res in results["datasets"].items():
        for v in VARIANTS:
            m = res["answers"][v]
            lines.append(f"| {ds} | {v} | {fmt(m['direction_correct'])} | {fmt(m['direction_none'])} | "
                         f"{fmt(m['insufficient_commits'])} | {fmt(m['cites_expected_runbook'])} |")
    lines += ["", "* C+ask: ask when the classifier predicts insufficient_evidence. D: ask only when the classifier "
              "and SemIf both find the evidence insufficient. SemIf only: ask when SemIf finds it insufficient."]
    (REPORT_DIR / "semif_results.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
