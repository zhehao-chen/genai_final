"""Experiment E: the agent loop, starting from each test incident's FIRST snapshot (about minute 5).

The agent gets only that early snapshot and investigates the simulated telemetry. The right
outcome is what a complete investigation can establish (telemetry.world_label): a definite
direction for 16 incidents, and "ask or explain the gap" for the 4 insufficient-evidence incidents
whose key data is unavailable or inconclusive. Baseline: the Copilot without tools (C+ask) on the
same snapshot. A judge (same LLM, no label) names the direction of each answer.

Traces and grades are cached in reports/agent_traces_<split>.jsonl.
Run:  python -m triage.evaluate_agent [--split val|test]   (API key; SemIf server used if running)
The validation split was used to check the evidence-check design before the test run.
"""
import argparse
import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from . import evaluate_answers as answers
from . import semif, telemetry
from .agent import build_agent_graph, evidence_text, run
from .classifier import load_classifier
from .config import LABELS, REPORT_DIR
from .metrics import apply_threshold
from .retrieval import RunbookIndex
from .split import load_split

WORKERS = 4
_lock = threading.Lock()


def load_traces(trace_file):
    if not trace_file.exists():
        return {}
    return {r["incident_id"]: r for r in map(json.loads, trace_file.read_text(encoding="utf-8").splitlines())}


def run_incident(row, graph, index):
    started = time.perf_counter()
    state = run(graph, row["observations"], row["incident_id"])
    seconds = round(time.perf_counter() - started, 1)
    seen = [{"runbook_id": k, "title": v} for k, v in state["runbooks_seen"].items()]
    record = {
        "incident_id": row["incident_id"], "family": row["scenario_family"], "minute": row["snapshot_minute"],
        "snapshot_label": row["triage_label"],
        "world_label": telemetry.world_label(telemetry.get_world(row["incident_id"]), row["signals"]),
        "expected_runbooks": telemetry.get_world(row["incident_id"])["runbooks"],
        "outcome": state["outcome"], "answer": state.get("answer"), "followup": state.get("followup"),
        "gap": state.get("gap"), "cited": state.get("cited", []), "unsupported": state.get("unsupported", []),
        "tool_calls": [{"tool": f["tool"], "metric": f.get("metric"), "status": f["status"]} for f in state["findings"]],
        "rounds": state["rounds"], "checks": state["checks"], "runbooks_seen": list(state["runbooks_seen"]),
        "seconds": seconds,
    }
    if state["outcome"] == "advice":
        record["judge"] = answers.judge(evidence_text(state), seen, state["answer"], index)
    return record


def baseline(row, clf, answer_cache):
    """The Copilot without tools on the same snapshot: ask, or system C's cached answer
    (test split only; None when no cached answer exists)."""
    probs = clf.predict_proba([row["observations"]])[0]
    if LABELS[int(apply_threshold(probs[None, :], clf.threshold)[0])] == "insufficient_evidence":
        return "none"
    grade = answer_cache.get((f"test/{row['incident_id']}/{row['snapshot_minute']}", "C", "judge"))
    return grade["direction"] if grade else None


def summarize(directions, world_labels):
    d, w = np.array(directions), np.array(world_labels)
    decisive, insufficient = w != "insufficient_evidence", w == "insufficient_evidence"
    return {"n_decisive": int(decisive.sum()), "n_insufficient": int(insufficient.sum()),
            "correct": float((d[decisive] == w[decisive]).mean()),
            "wrong": float(((d[decisive] != w[decisive]) & (d[decisive] != "none")).mean()),
            "asked": float((d[decisive] == "none").mean()),
            "insufficient_asked": float((d[insufficient] == "none").mean()),
            "insufficient_committed": float((d[insufficient] != "none").mean())}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", default="test", choices=["val", "test"])
    split = parser.parse_args().split
    trace_file = REPORT_DIR / f"agent_traces_{split}.jsonl"
    clf, index = load_classifier(), RunbookIndex()
    graph = build_agent_graph(clf, index)
    print("SemIf server:", "online" if semif.available() else "offline (classifier-only evidence check)")
    rows = [r for r in load_split(split) if r["snapshot_index"] == 1]
    traces = load_traces(trace_file)
    todo = [r for r in rows if r["incident_id"] not in traces]

    def work(row):
        record = run_incident(row, graph, index)
        with _lock:
            traces[row["incident_id"]] = record
            with trace_file.open("a", encoding="utf-8") as f:
                f.write(json.dumps(record) + "\n")
        print(f"  {row['incident_id']} {record['family'][:28]:28s} -> {record['outcome']:6s} "
              f"{record.get('judge', {}).get('direction', '')} ({len(record['tool_calls'])} tool calls)")

    with ThreadPoolExecutor(max_workers=WORKERS) as pool:
        list(pool.map(work, todo))

    records = [traces[r["incident_id"]] for r in rows]
    answer_cache = answers.load_cache()
    agent_dirs = [r["judge"]["direction"] if r["outcome"] == "advice" else "none" for r in records]
    base_dirs = [baseline(r, clf, answer_cache) for r in rows]
    world = [r["world_label"] for r in records]
    has_baseline = None not in base_dirs
    advice = [r for r in records if r["outcome"] == "advice" and r["world_label"] != "insufficient_evidence"]
    stats = {
        "split": split, "agent": summarize(agent_dirs, world),
        "no_tools": summarize(base_dirs, world) if has_baseline else None,
        "tool_calls_mean": float(np.mean([len(r["tool_calls"]) for r in records])),
        "rounds_mean": float(np.mean([r["rounds"] for r in records])),
        "semif_calls_mean": float(np.mean([sum(c["source"] == "SemIf" for c in r["checks"]) for r in records])),
        "seconds_mean": float(np.mean([r["seconds"] for r in records])),
        "cites_expected_runbook": float(np.mean([bool(set(r["cited"]) & set(r["expected_runbooks"])) for r in advice]))
        if advice else None,
        "unsupported_citations": float(np.mean([bool(r["unsupported"]) for r in advice])) if advice else None,
    }
    (REPORT_DIR / f"agent_results_{split}.json").write_text(json.dumps({"stats": stats, "records": records}, indent=2))

    a, b = stats["agent"], stats["no_tools"]
    lines = [f"# Experiment E: agent loop from the first snapshot (about minute 5), {split} split", "",
             f"{len(rows)} {split} incidents; the right outcome is what a complete investigation of the simulated "
             f"telemetry establishes ({a['n_decisive']} with a definite direction, {a['n_insufficient']} where the key "
             "data is unavailable or inconclusive).", "",
             "| System (same first snapshot) | Decisive: correct direction | Wrong direction | Asked | "
             "Insufficient: asked or explained the gap | Insufficient: committed |", "|---|---|---|---|---|---|",
             *([f"| Copilot without tools (C+ask) | {b['correct']:.0%} | {b['wrong']:.0%} | {b['asked']:.0%} | "
                f"{b['insufficient_asked']:.0%} | {b['insufficient_committed']:.0%} |"] if b else []),
             f"| Agent loop (tools + evidence check) | **{a['correct']:.0%}** | {a['wrong']:.0%} | {a['asked']:.0%} | "
             f"{a['insufficient_asked']:.0%} | {a['insufficient_committed']:.0%} |", "",
             f"Agent cost per incident: {stats['tool_calls_mean']:.1f} tool calls, {stats['rounds_mean']:.1f} LLM turns, "
             f"{stats['semif_calls_mean']:.1f} SemIf calls, {stats['seconds_mean']:.0f} s. "
             f"Advice on decisive incidents cites an expected runbook in {stats['cites_expected_runbook']:.0%} of cases; "
             f"unsupported citations in {stats['unsupported_citations']:.0%}."]
    (REPORT_DIR / f"agent_results_{split}.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
