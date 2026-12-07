"""Streamlit demo of the SRE Incident Triage Copilot (stage 4, L6).

TF-IDF + LR decides what to check first, BGE + FAISS finds the runbooks worth reading
(ranking adjusted by the classifier), and the LLM writes cited next steps, or the
workflow asks one follow-up question when the evidence is not enough. With the agent loop on,
the LLM first investigates with tools (simulated telemetry) and SemIf checks the evidence.
The second tab investigates several incidents of the same time window together.

Run:  .venv/bin/streamlit run app.py
"""
import json

import pandas as pd
import streamlit as st

from triage.classifier import load_classifier
from triage.config import ADVICE_MIN_CONFIDENCE, RERANK_MIN_CONFIDENCE
from triage import agent as agent_loop
from triage import correlation, windows
from triage.examples import EXAMPLES, SIMULATED, combine, first_snapshot
from triage.graph import build_graph
from triage.llm import backend, supports_tools
from triage.retrieval import RunbookIndex, load_retrieval_config
from triage import semif

st.set_page_config(page_title="Incident Triage Copilot", layout="wide")

PRETTY = {"deployment_regression": "Deployment regression", "capacity_saturation": "Capacity saturation",
          "dependency_failure": "Dependency failure", "configuration_issue": "Configuration issue",
          "insufficient_evidence": "Insufficient evidence"}
NODE_LABELS = {"classify": "Classifier (TF-IDF + LR)", "retrieve": "Runbook retrieval (BGE + FAISS)",
               "check_evidence": "Evidence check", "generate_advice": "LLM advice",
               "ask_followup": "Follow-up question"}


@st.cache_resource  # load once; reused on every rerun
def resources():
    classifier = load_classifier()   # default chosen by grouped CV: TF-IDF + LR
    index = RunbookIndex()           # rebuilt automatically only if a runbook changed
    agent_graph = agent_loop.build_agent_graph(classifier, index) if supports_tools() else None
    correlation_graph = correlation.build_correlation_graph(classifier, index) if supports_tools() else None
    return classifier, index, build_graph(classifier, index), agent_graph, correlation_graph


classifier, index, graph, agent_graph, correlation_graph = resources()
config = load_retrieval_config()
provider, model = backend()

with st.sidebar:
    st.subheader("Configuration")
    st.markdown("**Triage classifier:** TF-IDF + Logistic Regression")
    st.markdown(f"**Retrieval:** BGE + FAISS, {len(index.titles)} runbooks / {len(index.chunks)} chunks")
    guided = st.toggle("Classifier-guided ranking (system C)", value=True,
                       help="Off: plain BGE RAG (system B), same index and query.")
    st.caption(f"Soft weight α = {config['alpha']:g}, used when the top classifier score ≥ {RERANK_MIN_CONFIDENCE}; "
               "below that, runbooks are ranked by similarity only. The Copilot asks a follow-up "
               "question when the classifier says the evidence is insufficient.")
    semif_online = semif.available()
    use_semif = st.toggle("SemIf evidence check (experiment D)", value=semif_online, disabled=not semif_online,
                          help="When the classifier says the evidence is insufficient, the SemIf decision model "
                               "can veto the follow-up question. Start semif_server.py to enable it.")
    if semif_online:
        st.success(f"SemIf decision model: online ({semif.SEMIF_URL})")
    else:
        st.warning("SemIf decision model: offline. The evidence check uses the classifier only.")
    st.markdown(f"**LLM:** {provider} · `{model}`")
    st.caption("Set LLM_BACKEND=ollama|openai|openrouter to switch.")
    use_agent = st.toggle("Agent loop with tools", value=agent_graph is not None, disabled=agent_graph is None,
                          help="The LLM investigates the simulated telemetry before answering; SemIf checks the "
                               "evidence. Needs an API model with tool calling.")
    st.caption("Tools read simulated telemetry only for the 'Simulated with telemetry' examples; "
               "for other incidents they report that no telemetry is connected.")
    st.divider()
    st.caption("Simulated video-export service. The Copilot only suggests checks; "
               "a human decides and carries out any change.")

st.title("Incident Triage Copilot")
st.caption("TF-IDF + LR decides what to check first · BGE + FAISS finds the runbooks worth reading · "
           "the LLM writes cited next steps, or the Copilot asks one follow-up question.")


def load_example():
    name = st.session_state.example
    if not name:
        return
    if name in SIMULATED:
        st.session_state.update(alert=first_snapshot(SIMULATED[name]), changes="", logs="",
                                world_id=SIMULATED[name])
    else:
        st.session_state.update(EXAMPLES[name], world_id=None)
    st.session_state.pop("result", None)


def describe(node, changes):
    if node == "classify":
        top, p = changes["ranked"][0]
        return f"{PRETTY[top]} ({p:.2f})"
    if node == "retrieve":
        ids = ", ".join(h["runbook_id"] for h in changes["hits"])
        return ids + (" · ranking adjusted by the classifier" if any(h["boost"] for h in changes["hits"])
                      else " · similarity only")
    if node == "check_evidence":
        ev = changes["evidence"]
        semif_part = f", SemIf P(enough) = {ev['semif']['p_enough']:.2f}" if "semif" in ev else ""
        verdict = "sufficient → advice" if changes["sufficient"] else "insufficient → ask first"
        return f"{verdict} ({ev['source']}{semif_part})"
    if node == "generate_advice":
        return f"`{changes['llm']['model']}`, {changes['llm']['seconds']} s"
    if node == "ask_followup":
        return f"asks about {changes['followup_group'].replace('_', ' ')}"
    return ""


def render(state):
    top, p = state["ranked"][0]
    st.subheader("1 · Triage direction")
    ev = state.get("evidence", {})
    if ev.get("source", "").startswith("SemIf overrides"):
        st.markdown(f"The classifier found the evidence insufficient ({p:.2f}), but the SemIf decision model "
                    f"says it is enough (P = {ev['semif']['p_enough']:.2f}): the LLM decides the direction.")
    elif state["sufficient"]:
        st.markdown(f"Investigate first: **{PRETTY[top]}** (score {p:.2f})")
    elif top == "insufficient_evidence":
        st.markdown(f"**Not enough evidence yet** (score {p:.2f}): the Copilot asks before advising.")
    else:
        st.markdown(f"Leaning **{PRETTY[top]}**, but the score {p:.2f} is below {ADVICE_MIN_CONFIDENCE}: "
                    "the Copilot asks before advising.")
    scores = pd.DataFrame([{"Direction": PRETTY[label], "Score": score} for label, score in state["ranked"]])
    st.dataframe(scores, hide_index=True, width="stretch",
                 column_config={"Score": st.column_config.ProgressColumn("Score", min_value=0.0, max_value=1.0,
                                                                         format="%.2f")})

    st.subheader("2 · Runbooks (Top-3)")
    hits = pd.DataFrame([{"Rank": i + 1, "Runbook": h["runbook_id"], "Title": h["title"],
                          "Direction": PRETTY[h["direction"]], "Similarity": round(h["similarity"], 3),
                          "Boost": round(h["boost"], 3), "Score": round(h["score"], 3)}
                         for i, h in enumerate(state["hits"])])
    st.dataframe(hits, hide_index=True, width="stretch")
    for h in state["hits"]:
        with st.expander(f"{h['runbook_id']} · best match: {h['section']}"):
            st.write(h["passage"])

    if state["sufficient"]:
        st.subheader("3 · Suggested next steps")
        st.markdown(state["advice"])
        llm = state["llm"]
        st.caption(f"Generated by `{llm['model']}` ({llm['provider']}) in {llm['seconds']} s · "
                   f"cited: {', '.join(llm['cited']) or 'none'}")
        if llm["unsupported_citations"]:
            st.warning("Cited runbooks that were not retrieved (unsupported): "
                       + ", ".join(llm["unsupported_citations"]))
    else:
        st.subheader("3 · Follow-up question")
        st.info(state["followup"])
        missing = [m.replace("_", " ") for m in state.get("missing", [])]
        if missing:
            st.caption("Signals not in the description yet: " + ", ".join(missing))


def render_agent(state):
    top, p = state["ranked"][0]
    st.subheader("1 · Initial triage (before the loop)")
    st.markdown(f"Classifier: **{PRETTY[top]}** ({p:.2f}) · runbooks: "
                + ", ".join(h["runbook_id"] for h in state["hits"]))
    st.subheader("2 · Investigation")
    tools = [f for f in state["findings"] if f["tool"] != "search_runbooks"]
    if tools:
        st.dataframe(pd.DataFrame([{"Tool": f["tool"], "Metric": f.get("metric", ""), "Status": f["status"],
                                    "Reading": f.get("reading", "")} for f in tools]),
                     hide_index=True, width="stretch")
    else:
        st.caption("No tool calls.")
    checks = "; ".join(f"round {c['round']}: {'enough' if c['enough'] else 'not enough'} ({c['source']}"
                       + (f", P(enough) = {c['p_enough']}" if "p_enough" in c else "") + ")" for c in state["checks"])
    st.caption(f"{state['rounds']} LLM turns · evidence checks: {checks} · runbooks seen: "
               + ", ".join(state["runbooks_seen"]))
    if state["outcome"] == "advice":
        st.subheader("3 · Suggested next steps")
        st.markdown(state["answer"])
        st.caption(f"Cited: {', '.join(state['cited']) or 'none'}")
        if state["unsupported"]:
            st.warning("Cited runbooks that were not retrieved: " + ", ".join(state["unsupported"]))
    else:
        st.subheader("3 · Follow-up question and evidence gap")
        st.info(state["followup"])
        gap = state["gap"]
        st.caption(f"Checked: {', '.join(gap['checked']) or 'nothing'} · unavailable: "
                   f"{', '.join(gap['unavailable']) or 'none'}")


def render_window(state):
    st.subheader("1 · Each incident on its own (agent loop)")
    for incident_id, r in state["results"].items():
        with st.expander(f"{incident_id}: {'advice' if r['outcome'] == 'advice' else 'asked a follow-up question'}"):
            if r["outcome"] == "advice":
                st.markdown(r["answer"])
            else:
                st.info(r["followup"])
            st.caption("Evidence checked: " + "; ".join(f"{f['metric']} ({f['status']})" for f in r["findings"]))
    st.subheader("2 · Cross-incident checks")
    if state["findings"]:
        st.dataframe(pd.DataFrame([{"Check": f["check"], "Added automatically": "yes" if f.get("automatic") else "",
                                    "Result": json.dumps(f["result"])[:400]} for f in state["findings"]]),
                     hide_index=True, width="stretch")
    st.caption("Verdicts: " + "; ".join(f"{v['source']}: {v['choice']}" + (f" ({v['guard']})" if v.get("guard") else "")
                                       for v in state["verdicts"]))
    st.subheader("3 · Result")
    report = state["report"]
    if state["outcome"] == "common":
        st.success(f"Common root cause: {report.get('hypothesis', '')} (component: {report.get('component')})")
        for incident_id, ev in (report.get("per_incident_evidence") or {}).items():
            st.markdown(f"- **{incident_id}**: {ev}")
        if report.get("verify_next"):
            st.markdown("**Verify next**\n" + "\n".join(f"{i + 1}. {step}" for i, step in enumerate(report["verify_next"])))
    else:
        st.info(f"Keep the investigations independent ({state['reason']}). {report['note']}")
        if report.get("candidates"):
            st.caption("Candidates considered: " + "; ".join(report["candidates"]))


single_tab, multi_tab = st.tabs(["Single incident", "Multiple incidents (same time window)"])
with single_tab:
    left, right = st.columns([2, 3], gap="large")
    with left:
        st.selectbox("Load an example", list(SIMULATED) + list(EXAMPLES), index=None,
                     placeholder="Choose an example…", key="example", on_change=load_example)
        world_id = st.session_state.get("world_id")
        if use_agent:
            st.caption(f"Telemetry: simulated incident {world_id} connected" if world_id else "Telemetry: not connected")
        st.text_area("Alert summary", key="alert", height=80)
        st.text_area("Recent changes", key="changes", height=80)
        st.text_area("Logs and metrics", key="logs", height=150)
        run = st.button("Triage", type="primary", width="stretch")
        st.caption("Write in English: the classifier and the BGE model work on English text.")

    description = combine(st.session_state.get("alert", ""), st.session_state.get("changes", ""),
                          st.session_state.get("logs", ""))
    with right:
        if run and not description:
            st.warning("Describe the incident first.")
        elif run and use_agent:
            with st.status("Running the agent loop…", expanded=True) as status:
                state = agent_loop.run(agent_graph, description, world_id,
                                       on_update=lambda n, c: st.write(f"**{n}** · {agent_loop.describe(n, c)}"))
                status.update(label="Agent loop complete", state="complete", expanded=False)
            st.session_state.result = {**state, "mode": "agent"}
        elif run:
            state = {}
            with st.status("Running the triage graph…", expanded=True) as status:
                for update in graph.stream({"description": description, "guided": guided, "use_semif": use_semif},
                                           stream_mode="updates"):
                    for node, changes in update.items():
                        state.update(changes or {})
                        st.write(f"**{NODE_LABELS[node]}** · {describe(node, changes or {})}")
                status.update(label="Triage complete", state="complete", expanded=False)
            st.session_state.result = state
        if st.session_state.get("result"):
            result = st.session_state.result
            if result.get("mode") == "agent":
                render_agent(result)
            else:
                render(result)
        elif not run:
            st.info("Load an example or describe an incident, then press **Triage**.")

    with st.expander("LangGraph workflow (Mermaid)"):
        shown = agent_graph if use_agent and agent_graph is not None else graph
        st.code(shown.get_graph().draw_mermaid(), language="mermaid")

with multi_tab:
    if correlation_graph is None:
        st.warning("Cross-incident triage needs an API model with tool calling (set OPENAI_API_KEY or OPENROUTER_API_KEY).")
    else:
        names = {f"{w['id']} · {w['title']}": w["id"] for w in windows.windows()}
        window = windows.get_window(names[st.selectbox("Simulated time window", list(names), key="window_choice")])
        for column, incident in zip(st.columns(len(window["incidents"])), window["incidents"]):
            with column:
                st.markdown(f"**{incident['incident_id']}** · started {incident['started']}")
                st.caption(incident["description"])
        if st.button("Investigate together", type="primary", key="run_window"):
            with st.status("Running the cross-incident investigation…", expanded=True) as status:
                state = correlation.run(correlation_graph, window["id"],
                                        on_update=lambda n, c: st.write(f"**{n}** · {correlation.describe(n, c)}"))
                status.update(label="Cross-incident investigation complete", state="complete", expanded=False)
            st.session_state.window_result = {**state, "window_id": window["id"]}
        result = st.session_state.get("window_result")
        if result and result["window_id"] == window["id"]:
            render_window(result)
        st.caption("Each incident is first investigated on its own by the agent loop. Then the Copilot checks shared "
                   "dependencies, the change calendar, the blast radius and component health, and SemIf decides "
                   "whether the evidence supports one common root cause.")
