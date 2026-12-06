"""Answer-quality experiment (stage 5): A vs B vs C with the same LLM.

Systems (same prompt template and backend; generation temperature 0.2):
  A       LLM only
  B       plain BGE + FAISS RAG (Top-3) + LLM
  C       classifier-guided RAG (Top-3) + the classifier's direction in the prompt + LLM
  C+ask   the Copilot as deployed: C, except that when the classifier predicts
          insufficient_evidence it asks its follow-up question instead
  C+ask@0.5  the same with the tested 0.5 advice gate (also asks when the top score < 0.5)

A judge (same LLM, temperature 0) reads every answer WITHOUT the true label and returns the
direction the answer tells the engineer to investigate first (closed set, or "none") and
rubric scores. Direction accuracy compares that direction with the label.

Answers and grades are cached in reports/answers.jsonl, so a rerun only calls the API for
missing ones. Requires an API backend (the local 1B model is too weak to grade).
Run:  python -m triage.evaluate_answers
"""
import json
import re
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict

import numpy as np

from .advice import check_citations, generate_advice
from .classifier import load_classifier
from .config import LABELS, REPORT_DIR
from .evaluate_classifiers import load_handwritten
from .evidence import choose_followup, is_sufficient
from .llm import backend, chat
from .metrics import apply_threshold
from .retrieval import TOP_K, RunbookIndex, load_retrieval_config
from .split import load_split

CACHE_FILE = REPORT_DIR / "answers.jsonl"
SYSTEMS = ["A", "B", "C", "C+ask", "C+ask@0.5"]
GATES = {"C+ask": 0.0, "C+ask@0.5": 0.5}   # advice gate per Copilot variant
DIRECTIONS = [label for label in LABELS if label != "insufficient_evidence"] + ["none"]
WORKERS = 8

JUDGE_SYSTEM = """You grade answers of an incident-triage assistant for a video-export service
(export API -> job queue -> transcode workers -> object storage -> publish step).
You see the incident description, the runbook excerpts the assistant was given (if any) and
its answer. Grade the answer, not the incident. Be strict and do not reward length.

Return only a JSON object with these keys:
"direction": the ONE direction the answer tells the engineer to investigate first:
  "deployment_regression" (a release or new version), "capacity_saturation" (queue, worker
  capacity, traffic), "dependency_failure" (object storage, database, CDN, third-party API),
  "configuration_issue" (config, quota, permissions, feature flags, credentials), or "none" if
  it does not commit to one direction (for example it says the evidence is not enough yet, or
  it only asks for more data).
"actionable": 1-5, how concrete and checkable the next steps are (5 = specific checks an
  on-call engineer can run right now). null if the answer is only a question.
"grounded": 1-5, how well the claims are supported by the incident description and the
  excerpts (5 = every claim supported, nothing invented). Without excerpts, judge against the
  description only. null if the answer is only a question.
"missing_info_specific": 1-5, how specific its request or list of missing information is
  (5 = names the exact metric or breakdown that would change the decision, such as "failure
  rate split by version"; 1 = generic or none)."""

_lock = threading.Lock()


def load_cache():
    cache = {}
    if CACHE_FILE.exists():
        for line in CACHE_FILE.read_text(encoding="utf-8").splitlines():
            record = json.loads(line)
            cache[(record["key"], record["system"], record["kind"])] = record
    return cache


def save(cache, record):
    with _lock:
        cache[(record["key"], record["system"], record["kind"])] = record
        with CACHE_FILE.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")


def excerpts_text(index, hits):
    if not hits:
        return "none"
    return "\n\n".join(f"[{h['runbook_id']}] {h['title']}\n"
                       f"{index.runbook_text(h['runbook_id']).split(chr(10), 1)[1].strip()}" for h in hits)


def parse_json(text):
    match = re.search(r"\{.*\}", text, re.S)
    data = json.loads(match.group(0) if match else text)
    if data.get("direction") not in DIRECTIONS:
        raise ValueError(f"bad direction {data.get('direction')!r}")
    return data


def judge(description, hits, answer, index):
    user = (f"Incident description:\n{description}\n\nRunbook excerpts given to the assistant:\n"
            f"{excerpts_text(index, hits)}\n\nAnswer to grade:\n{answer}")
    for _ in range(3):
        result = chat(JUDGE_SYSTEM, user, temperature=0.0)
        try:
            return {**parse_json(result["text"]), "judge_model": result["model"]}
        except (ValueError, json.JSONDecodeError, AttributeError):
            continue
    raise RuntimeError("judge did not return valid JSON")


def prepare(dataset, rows, clf, index, config):
    probs = clf.predict_proba([r["observations"] for r in rows])
    items = []
    for r, p in zip(rows, probs):
        direction = LABELS[int(apply_threshold(p[None, :], clf.threshold)[0])]
        ranked = sorted(zip(LABELS, map(float, p)), key=lambda kv: -kv[1])
        hits_b = [asdict(h) for h in index.search(r["observations"], TOP_K, p, alpha=0.0)]
        hits_c = [asdict(h) for h in index.search(r["observations"], TOP_K, p, alpha=config["alpha"],
                                                  min_confidence=config["min_confidence"])]
        sufficient = {name: is_sufficient(direction, float(p.max()), gate) for name, gate in GATES.items()}
        items.append({"key": f"{dataset}/{r['incident_id']}/{r.get('snapshot_minute')}", "dataset": dataset,
                      "row": r, "ranked": ranked, "hits": {"A": [], "B": hits_b, "C": hits_c},
                      "sufficient": sufficient,   # per Copilot variant
                      "followup": choose_followup(r["observations"], p)[1]})
    return items


def run_item(item, index, cache):
    desc = item["row"]["observations"]
    for system in ("A", "B", "C"):
        if (item["key"], system, "answer") not in cache:
            hits = item["hits"][system]
            result = generate_advice(desc, hits=hits or None, index=index if hits else None,
                                     ranked=item["ranked"] if system == "C" else None)
            save(cache, {"key": item["key"], "system": system, "kind": "answer", "text": result["text"],
                         "model": result["model"], "seconds": result["seconds"]})
        if (item["key"], system, "judge") not in cache:
            answer = cache[(item["key"], system, "answer")]["text"]
            save(cache, {"key": item["key"], "system": system, "kind": "judge",
                         **judge(desc, item["hits"][system], answer, index)})
    if not all(item["sufficient"].values()) and (item["key"], "C+ask", "judge") not in cache:
        # cache key "C+ask" = the judge's grade of the follow-up question (shared by both variants)
        save(cache, {"key": item["key"], "system": "C+ask", "kind": "judge",
                     **judge(desc, [], f"Follow-up question: {item['followup']}", index)})


def collect(items, cache):
    """One record per (item, system) with the answer text and the judge's grades."""
    out = []
    for item in items:
        for system in SYSTEMS:
            asked = system in GATES and not item["sufficient"][system]
            src = "C+ask" if asked else ("C" if system in GATES else system)
            grade = cache[(item["key"], src, "judge")]
            text = f"Follow-up question: {item['followup']}" if src == "C+ask" else \
                cache[(item["key"], src, "answer")]["text"]
            hits = [] if src == "C+ask" else item["hits"][src]
            cited, unsupported = check_citations(text, [h["runbook_id"] for h in hits])
            out.append({"key": item["key"], "dataset": item["dataset"], "system": system,
                        "label": item["row"]["triage_label"], "expected": item["row"]["expected_runbook_ids"],
                        "asked": asked, "cited": cited, "unsupported": unsupported,
                        **{k: grade.get(k) for k in ("direction", "actionable", "grounded",
                                                     "missing_info_specific", "judge_model")}})
            if asked:  # a follow-up question does not commit to a direction, whatever the judge says
                out[-1]["judge_direction"], out[-1]["direction"] = out[-1]["direction"], "none"
    return out


def summarize(records):
    def mean(values):
        values = [v for v in values if isinstance(v, (int, float))]
        return float(np.mean(values)) if values else None

    definite = [r for r in records if r["label"] != "insufficient_evidence"]
    insufficient = [r for r in records if r["label"] == "insufficient_evidence"]
    advice = [r for r in definite if not r["asked"]]
    return {
        "n_definite": len(definite), "n_insufficient": len(insufficient),
        "direction_correct": mean([r["direction"] == r["label"] for r in definite]),
        "direction_wrong": mean([r["direction"] not in (r["label"], "none") for r in definite]),
        "direction_none": mean([r["direction"] == "none" for r in definite]),
        "actionable": mean([r["actionable"] for r in advice]),
        "grounded": mean([r["grounded"] for r in advice]),
        "cites_expected_runbook": mean([bool(set(r["cited"]) & set(r["expected"])) for r in advice]),
        "unsupported_citations": mean([bool(r["unsupported"]) for r in advice]),
        "insufficient_commits": mean([r["direction"] != "none" for r in insufficient]),
        "missing_info_specific": mean([r["missing_info_specific"] for r in insufficient]),
    }


def fmt(x, pct=True):
    if x is None:
        return "n/a"
    return f"{x:.0%}" if pct else f"{x:.2f}"


def main():
    provider, model = backend()
    if provider == "ollama":
        raise SystemExit("Set OPENAI_API_KEY or OPENROUTER_API_KEY: the local 1B model cannot grade reliably.")
    print(f"Backend: {provider} / {model}")
    clf, index, config = load_classifier(), RunbookIndex(), load_retrieval_config()
    items = (prepare("test", load_split("test"), clf, index, config)
             + prepare("handwritten", load_handwritten(), clf, index, config))
    cache = load_cache()
    with ThreadPoolExecutor(max_workers=WORKERS) as pool:
        for i, _ in enumerate(pool.map(lambda it: run_item(it, index, cache), items), 1):
            if i % 10 == 0 or i == len(items):
                print(f"  {i}/{len(items)} incidents done")

    records = collect(items, cache)
    results = {"backend": {"provider": provider, "model": model},
               "summary": {ds: {s: summarize([r for r in records if r["dataset"] == ds and r["system"] == s])
                                for s in SYSTEMS} for ds in ("test", "handwritten")}}
    (REPORT_DIR / "answer_results.json").write_text(json.dumps({**results, "records": records}, indent=2))

    lines = ["# Answer quality: A (LLM only) vs B (plain RAG) vs C (classifier-guided RAG)", "",
             f"Generator and judge: `{model}` ({provider}). The judge does not see the label.", "",
             "| Set | System | Definite: correct direction | Wrong direction | No direction | Actionable (1-5) | "
             "Grounded (1-5) | Cites an expected runbook | Unsupported citation | Insufficient: commits to a "
             "direction | Missing-info specificity (1-5) |",
             "|---|---|---|---|---|---|---|---|---|---|---|"]
    for ds in ("test", "handwritten"):
        for s in SYSTEMS:
            m = results["summary"][ds][s]
            lines.append(f"| {ds} (n={m['n_definite']}+{m['n_insufficient']}) | {s} | {fmt(m['direction_correct'])} | "
                         f"{fmt(m['direction_wrong'])} | {fmt(m['direction_none'])} | {fmt(m['actionable'], False)} | "
                         f"{fmt(m['grounded'], False)} | {fmt(m['cites_expected_runbook'])} | "
                         f"{fmt(m['unsupported_citations'])} | {fmt(m['insufficient_commits'])} | "
                         f"{fmt(m['missing_info_specific'], False)} |")
    lines += ["", "* Definite = snapshots whose label is a direction; insufficient = insufficient_evidence snapshots.",
              "* Actionable, grounded and citations are averaged over answers that give advice "
              "(C+ask asks a question instead on some snapshots).",
              "* A has no runbooks, so it cannot cite one."]
    (REPORT_DIR / "answer_results.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
