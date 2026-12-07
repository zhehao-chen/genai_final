"""Experiment F: cross-incident triage on the 10 simulated windows (triage/windows.py).

Each window is run once through the cross-incident graph (triage/correlation.py): the agent loop
per incident, then the cross-incident investigation. Correct outcomes:
  common windows      -> "common" with the right shared component
  independent windows -> kept independent (no false merge)
  unresolved windows  -> kept independent, ideally because the evidence is insufficient
Baseline: merge the incidents when their own investigations name the same direction (judged
from each incident's answer; a follow-up question counts as no direction).
Traces are cached in reports/correlation_traces.jsonl.
Run:  python -m triage.evaluate_correlation   (API key; SemIf server used if running)
"""
import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor

from . import correlation, semif, windows
from . import evaluate_answers as answers
from .classifier import load_classifier
from .config import REPORT_DIR
from .retrieval import RunbookIndex

TRACE_FILE = REPORT_DIR / "correlation_traces.jsonl"
WORKERS = 3
_lock = threading.Lock()


def load_traces():
    if not TRACE_FILE.exists():
        return {}
    return {r["window"]: r for r in map(json.loads, TRACE_FILE.read_text(encoding="utf-8").splitlines())}


def run_window(graph, index, window):
    started = time.perf_counter()
    state = correlation.run(graph, window["id"])
    incidents = {}
    for inc in window["incidents"]:
        r = state["results"][inc["incident_id"]]
        direction = "none"
        if r["outcome"] == "advice":
            evidence = " ".join([inc["description"]] + [f["reading"] for f in r["findings"] if f["status"] == "ok"])
            seen = [{"runbook_id": rb, "title": index.titles.get(rb, rb)} for rb in r["runbooks_seen"]]
            direction = answers.judge(evidence, seen, r["answer"], index)["direction"]
        incidents[inc["incident_id"]] = {"outcome": r["outcome"], "direction": direction,
                                         "world_direction": inc["world"]["primary"]}
    report = state.get("report", {})
    return {"window": window["id"], "title": window["title"], "truth": window["truth"],
            "truth_component": window["component"], "outcome": state["outcome"], "reason": state.get("reason"),
            "component": report.get("component", "none") if state["outcome"] == "common" else "none",
            "hypothesis": report.get("hypothesis") or report.get("note"), "verdicts": state["verdicts"],
            "cross_checks": [f["check"] for f in state["findings"]], "rounds": state["rounds"],
            "extra_checks": state["extra_checks"], "incidents": incidents,
            "seconds": round(time.perf_counter() - started, 1)}


def correct(record):
    if record["truth"] == "common":
        return record["outcome"] == "common" and record["component"] == record["truth_component"]
    return record["outcome"] == "independent"


def naive(record):
    directions = {i["direction"] for i in record["incidents"].values()}
    return "common" if len(directions) == 1 and "none" not in directions else "independent"


def main():
    clf, index = load_classifier(), RunbookIndex()
    graph = correlation.build_correlation_graph(clf, index)
    print("SemIf server:", "online" if semif.available() else "offline (LLM verdict)")
    traces = load_traces()
    todo = [w for w in windows.windows() if w["id"] not in traces]

    def work(window):
        record = run_window(graph, index, window)
        with _lock:
            traces[window["id"]] = record
            with TRACE_FILE.open("a", encoding="utf-8") as f:
                f.write(json.dumps(record) + "\n")
        print(f"  {window['id']} truth {window['truth']}/{window['component']} -> {record['outcome']} "
              f"{record['component'] if record['outcome'] == 'common' else record['reason']}")

    with ThreadPoolExecutor(max_workers=WORKERS) as pool:
        list(pool.map(work, todo))

    records = [traces[w["id"]] for w in windows.windows()]
    groups = {"common": [r for r in records if r["truth"] == "common"],
              "independent": [r for r in records if r["truth"] == "independent"],
              "unresolved": [r for r in records if r["truth"] == "unresolved"]}
    stats = {
        "copilot_correct": sum(map(correct, records)),
        "naive_correct": sum((naive(r) == "common") == (r["truth"] == "common") for r in records),
        "common_detected_right_component": sum(correct(r) for r in groups["common"]),
        "naive_common_detected": sum(naive(r) == "common" for r in groups["common"]),
        "independent_kept_apart": sum(r["outcome"] == "independent" for r in groups["independent"]),
        "naive_independent_kept_apart": sum(naive(r) == "independent" for r in groups["independent"]),
        "unresolved_kept_apart": sum(r["outcome"] == "independent" for r in groups["unresolved"]),
        "unresolved_flagged_insufficient": sum(r.get("reason") == "insufficient" for r in groups["unresolved"]),
        "naive_unresolved_kept_apart": sum(naive(r) == "independent" for r in groups["unresolved"]),
        "seconds_mean": sum(r["seconds"] for r in records) / len(records),
    }
    (REPORT_DIR / "correlation_results.json").write_text(json.dumps({"stats": stats, "records": records}, indent=2))

    def show(r):
        return f"common: {r['component']}" if r["outcome"] == "common" else f"independent ({r['reason']})"

    lines = ["# Experiment F: cross-incident triage (10 simulated windows, 2 incidents each)", "",
             "| Window | Truth | Directions found per incident | Same-direction baseline | Copilot | |",
             "|---|---|---|---|---|---|"]
    for r in records:
        dirs = ", ".join(i["direction"].split("_")[0] for i in r["incidents"].values())
        truth = f"common: {r['truth_component']}" if r["truth"] == "common" else r["truth"]
        lines.append(f"| {r['window']} {r['title']} | {truth} | {dirs} | {naive(r)} | {show(r)} | "
                     f"{'✓' if correct(r) else '✗'} |")
    lines += ["", f"Copilot: {stats['copilot_correct']}/10 windows right (common cause with the right component "
              f"{stats['common_detected_right_component']}/5, independent kept apart {stats['independent_kept_apart']}/3, "
              f"unresolved kept apart {stats['unresolved_kept_apart']}/2, of which flagged as insufficient evidence "
              f"{stats['unresolved_flagged_insufficient']}/2). Same-direction baseline: {stats['naive_correct']}/10 "
              f"(common detected {stats['naive_common_detected']}/5, independent kept apart "
              f"{stats['naive_independent_kept_apart']}/3, unresolved kept apart {stats['naive_unresolved_kept_apart']}/2). "
              f"About {stats['seconds_mean']:.0f} s per window."]
    (REPORT_DIR / "correlation_results.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
