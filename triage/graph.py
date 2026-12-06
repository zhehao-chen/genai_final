"""LangGraph workflow of the Copilot (stage 4, L6 conditional edges).

    START -> classify -> retrieve -> check_evidence -> generate_advice -> END   (evidence sufficient)
                                                   -> ask_followup    -> END   (insufficient)
    classify = TF-IDF + LR; retrieve = BGE + FAISS over the whole library, ranking adjusted
    by the classifier's scores (soft weight, see triage/retrieval.py).

Run a demo incident through the graph (three snapshots of one test incident):
    python -m triage.graph
"""
import json
from dataclasses import asdict
from typing import TypedDict

import numpy as np
from langgraph.graph import END, START, StateGraph

from .advice import generate_advice
from .config import LABELS
from .evidence import choose_followup, detect_signals, evidence_decision
from .metrics import apply_threshold
from .retrieval import TOP_K, load_retrieval_config


class TriageState(TypedDict, total=False):
    description: str
    guided: bool          # True: classifier adjusts the retrieval ranking (system C); False: plain RAG (B)
    use_semif: bool       # True: SemIf can veto a follow-up question (experiment D) if its server runs
    probs: list           # classifier scores, in LABELS order
    ranked: list          # [(label, score)] sorted
    direction: str        # predicted triage label
    hits: list            # Top-3 runbooks (RunbookHit dicts)
    sufficient: bool
    evidence: dict        # who decided (classifier / SemIf) and SemIf's probabilities
    present: list         # signal groups found in the description
    followup_group: str
    followup: str
    missing: list
    advice: str
    llm: dict             # model, provider, seconds


def build_graph(classifier, index):
    config = load_retrieval_config()

    def classify(state: TriageState):
        probs = classifier.predict_proba([state["description"]])[0]
        direction = LABELS[int(apply_threshold(probs[None, :], classifier.threshold)[0])]
        ranked = sorted(zip(LABELS, map(float, probs)), key=lambda kv: -kv[1])
        return {"probs": [float(p) for p in probs], "ranked": ranked, "direction": direction}

    def retrieve(state: TriageState):
        guided = state.get("guided", True)
        hits = index.search(state["description"], TOP_K, np.array(state["probs"]),
                            alpha=config["alpha"] if guided else 0.0, min_confidence=config["min_confidence"])
        return {"hits": [asdict(h) for h in hits]}

    def check_evidence(state: TriageState):
        present, _ = detect_signals(state["description"])
        evidence = evidence_decision(state["description"], state["direction"], max(state["probs"]),
                                     use_semif=state.get("use_semif", True))
        return {"sufficient": evidence["sufficient"], "evidence": evidence, "present": present}

    def generate(state: TriageState):
        result = generate_advice(state["description"], hits=state["hits"], index=index, ranked=state["ranked"])
        return {"advice": result.pop("text"), "llm": result}

    def ask_followup(state: TriageState):
        group, question, missing = choose_followup(state["description"], np.array(state["probs"]))
        return {"followup_group": group, "followup": question, "missing": missing}

    def route(state: TriageState):
        return "generate_advice" if state["sufficient"] else "ask_followup"

    g = StateGraph(TriageState)
    g.add_node("classify", classify)
    g.add_node("retrieve", retrieve)
    g.add_node("check_evidence", check_evidence)
    g.add_node("generate_advice", generate)
    g.add_node("ask_followup", ask_followup)
    g.add_edge(START, "classify")
    g.add_edge("classify", "retrieve")
    g.add_edge("retrieve", "check_evidence")
    g.add_conditional_edges("check_evidence", route, ["generate_advice", "ask_followup"])
    g.add_edge("generate_advice", END)
    g.add_edge("ask_followup", END)
    return g.compile()


def main():
    from .classifier import load_classifier
    from .examples import EXAMPLES, combine
    from .retrieval import RunbookIndex
    graph = build_graph(load_classifier(), RunbookIndex())
    for name, fields in EXAMPLES.items():
        state = graph.invoke({"description": combine(**fields), "guided": True})
        print(f"\n=== {name} ===\n{combine(**fields)}")
        print("classifier:", ", ".join(f"{k} {v:.2f}" for k, v in state["ranked"][:2]))
        print("top-3 runbooks:", ", ".join(f"{h['runbook_id']} ({h['score']:.2f})" for h in state["hits"]))
        if state["sufficient"]:
            print(f"advice ({state['llm']['model']}, {state['llm']['seconds']} s):\n{state['advice']}")
        else:
            print("follow-up:", state["followup"])
    print("\nMermaid:\n" + graph.get_graph().draw_mermaid())


if __name__ == "__main__":
    main()
