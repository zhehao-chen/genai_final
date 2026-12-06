"""Evidence check and follow-up question (stage 4, rule version; SemIf can replace it later).

* Sufficient evidence = the classifier picks a definite direction (not insufficient_evidence)
  with a score of at least ADVICE_MIN_CONFIDENCE (0 by default: see triage/config.py).
* Otherwise the Copilot asks ONE question: the signal that would confirm the most likely
  definite direction(s), found by simple keyword checks on the description. Sentences that
  say a metric is NOT available yet ("worker dashboards are still loading") do not count.
"""
import re

import numpy as np

from .config import ADVICE_MIN_CONFIDENCE, LABELS

# Signal groups the follow-up question can ask about
PATTERNS = {
    "version_split": r"by version|by build|version breakdown|split by|old and new|new and old|both v\d|"
                     r"(?:new|old|previous|stable) (?:version|build|api version|pods|pool)|same on v|canary|"
                     r"pods look healthy|concentrated on v|\d+\.\d+ (?:and|vs) v?\d+\.\d+ (?:workers|pods)|fail equally",
    "worker_capacity": r"\bcpu\b|utili[sz]ation|\bidle\b|\bbusy\b|saturat|free slots|autoscaler|\bhpa\b|replicas|"
                       r"worker pool|worker nodes|pegged|full capacity",
    "dependency": r"storage|\bbucket\b(?! (?:access policy|permissions))|\bs3\b|database|\bdb\b|postgres|\bcdn\b|publish|partner|third-party|upstream|"
                  r"\b5xx\b|\b50[234]\b",
    "scope": r"\bregions?\b(?! routing)|routed to|\b(?:us|eu|ap)-[a-z]+-\d\b|\b(?:eu|us|apac|emea)\b|tenant|accounts|\btiers?\b|global",
    "config_change": r"config|feature flag|\bflag\b|quota|permission|polic(?:y|ies)|\biam\b|credential|secret|"
                     r"\b40[13]\b|accessdenied|unauthori[sz]ed|\b429\b|routing (?:table|config)|ops changed",
}
# Context mentions (not asked about directly, but they decide which question matters)
CONTEXT = {
    "deploy": r"deploy|release|rolled out|rollout|\bbuild\b|shipped|pushed worker|v?\d+\.\d+\s*->",
    "backlog": r"queue|backlog|pending|piling up|wait time",
}
ABSENT = re.compile(
    r"not available|still loading|not been (?:checked|reviewed)|nobody has|have not (?:looked|checked)|haven't|"
    r"no idea|waiting on|aren't in|isn't in|metrics stack is down|that's all we have|"
    r"\bno\b[^.]*\b(?:data|metrics|numbers|dashboards?)\b|\bno (?:deployments?|deploys?|releases?)\b|shows no releases",
    re.I)

QUESTIONS = {
    "version_split": "Is the failure concentrated on one version? Please share the failure rate of the new "
                     "and the old build separately.",
    "worker_capacity": "Are the transcode workers saturated (CPU, busy slots, autoscaler at max) or mostly idle "
                       "while jobs wait?",
    "dependency": "What do object storage, the metadata database and the publishing API show: any change in "
                  "latency or error rate?",
    "scope": "Is the failure limited to one region or tenant group, or is it global?",
    "config_change": "Were there any configuration, quota, permission or credential changes in the last hour?",
    "only_failure_rate": "Are the failures concentrated on one version, or on one specific export stage "
                         "(transcode, upload, publish)?",
    "error_types": "Which error types dominate in the logs: timeouts, 403/401, 429, 5xx or OOMKilled?",
}
# Which missing signal would confirm each definite direction (in order)
CONFIRMS = {
    "deployment_regression": ["version_split"],
    "capacity_saturation": ["worker_capacity"],
    "dependency_failure": ["dependency", "version_split"],
    "configuration_issue": ["config_change", "scope"],
}
DEFAULT_ORDER = ["version_split", "worker_capacity", "dependency", "scope", "config_change"]


def detect_signals(description):
    """Return (present groups, context mentions) found in sentences that report a fact."""
    sentences = [s for s in re.split(r"(?<=[.!?])\s+", description) if s and not ABSENT.search(s)]
    text = " ".join(sentences)
    present = [g for g, p in PATTERNS.items() if re.search(p, text, re.I)]
    context = [g for g, p in CONTEXT.items() if re.search(p, text, re.I)]
    return present, context


def choose_followup(description, probs):
    """Pick ONE follow-up question. Returns (group, question, missing groups)."""
    present, context = detect_signals(description)
    missing = [g for g in DEFAULT_ORDER if g not in present]
    if not present and not context:          # only "failure rate went up"
        return "only_failure_rate", QUESTIONS["only_failure_rate"], missing
    # 1. Context: a fact that is decisive only together with a missing signal
    #    (a deploy without a version split, a backlog without worker data, a config change
    #    without its scope, a scoped failure without the list of changes)
    if "deploy" in context and "version_split" in missing:
        return "version_split", QUESTIONS["version_split"], missing
    if "backlog" in context and "worker_capacity" in missing:
        return "worker_capacity", QUESTIONS["worker_capacity"], missing
    if "config_change" in present and "scope" in missing:
        return "scope", QUESTIONS["scope"], missing
    if "scope" in present and "config_change" in missing:
        return "config_change", QUESTIONS["config_change"], missing
    # 2. Confirm the classifier's most likely definite directions
    definite = [LABELS[i] for i in np.argsort(probs)[::-1] if LABELS[i] != "insufficient_evidence"]
    for label in definite[:2]:
        for group in CONFIRMS[label]:
            if group in missing:
                return group, QUESTIONS[group], missing
    # 3. Anything still missing, else ask for error types
    if missing:
        return missing[0], QUESTIONS[missing[0]], missing
    return "error_types", QUESTIONS["error_types"], missing


def is_sufficient(direction, confidence, min_confidence=ADVICE_MIN_CONFIDENCE):
    return direction != "insufficient_evidence" and confidence >= min_confidence


def evidence_decision(description, direction, confidence, use_semif=True):
    """Experiment D: ask a follow-up question only if the classifier AND the SemIf decision model
    both find the evidence insufficient. The classifier rarely advises on insufficient evidence
    but often asks although the evidence is there (new wording), so SemIf gets a veto on asking.
    Without a running SemIf server this is the classifier-only check (system C+ask)."""
    if is_sufficient(direction, confidence):
        return {"sufficient": True, "source": "classifier"}
    if use_semif:
        from . import semif
        if semif.available():
            decision = semif.decide(description)
            if decision["choice"] == "enough":
                return {"sufficient": True, "source": "SemIf overrides the classifier", "semif": decision}
            return {"sufficient": False, "source": "classifier and SemIf agree", "semif": decision}
        return {"sufficient": False, "source": "classifier (SemIf offline)"}
    return {"sufficient": False, "source": "classifier"}
