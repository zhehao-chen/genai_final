"""SemIf decision model (L7) for the evidence check: is there enough evidence to advise?

The local SemIf server (semif_server.py, from HW7) answers a closed multiple-choice question
with option probabilities; no text is generated. Same HTTP call as HW7 7-2.py. If the server is
not running, callers fall back to the classifier-only check.

Three ways of asking were compared on the VALIDATION split (triage/evaluate_semif.py); the
chosen one is stored in models/semif.json and used by default.
"""
import json
import os
import urllib.error
import urllib.request

from .config import MODEL_DIR

SEMIF_URL = os.getenv("SEMIF_URL", "http://127.0.0.1:8765")
CONFIG_FILE = MODEL_DIR / "semif.json"
SERVICE = "a video-export service (export API, job queue, transcode workers, object storage, publish step)"

# name -> (question, options, ids that mean "enough evidence")
PROMPTS = {
    "binary": (
        f"For {SERVICE}: do these early incident observations already single out ONE direction to investigate "
        "first (a release regression, capacity saturation, a failing dependency, or a configuration change)?",
        [{"id": "enough",
          "description": "Yes. The observations single out one direction, for example: the new version fails much "
                         "more than the old one; the queue backs up while workers are saturated or lost; object "
                         "storage, the database, the CDN or a third-party API shows errors or timeouts; or a config, "
                         "quota, permission or credential change explains failures, possibly limited to one region "
                         "or tenant group."},
         {"id": "not_enough",
          "description": "No. Only symptoms are known, such as the overall failure rate, a recent deploy, a traffic "
                         "spike or a growing queue, and the decisive facts (failure rate per version, worker "
                         "utilization, dependency metrics, or the scope and cause of a config change) are still "
                         "missing."}],
        {"enough"}),
    "five_way": (
        f"For {SERVICE}: which direction is best supported by the facts STATED in these early observations? "
        "Choose 'not enough evidence yet' if none of the decisive facts is stated.",
        [{"id": "deployment", "description": "A release regression: the new version or canary fails clearly more "
                                             "than the old version."},
         {"id": "capacity", "description": "Capacity: the queue backs up while workers are saturated, or worker "
                                           "capacity was lost."},
         {"id": "dependency", "description": "A failing dependency: object storage, the database, the CDN or a "
                                             "third-party API shows errors, timeouts or high latency."},
         {"id": "configuration", "description": "A configuration problem: permission, credential or quota errors, "
                                                "or a config change with failures limited to one region or tenant."},
         {"id": "not_enough", "description": "Not enough evidence yet: only symptoms are known (the overall failure "
                                             "rate, a recent deploy, a traffic spike or a growing queue)."}],
        {"deployment", "capacity", "dependency", "configuration"}),
    "facts": (
        "Is at least one of these decisive facts stated in the observations: the new version failing clearly more "
        "than the old one; a growing queue together with saturated or lost worker capacity; errors, timeouts or "
        "high latency from object storage, the database, the CDN or a third-party API; permission, credential or "
        "quota errors; or a config change with failures limited to one region or tenant group?",
        [{"id": "yes", "description": "Yes, at least one of these facts is stated."},
         {"id": "no", "description": "No, none of these facts is stated."}],
        {"yes"}),
}


def default_prompt():
    if CONFIG_FILE.exists():
        return json.loads(CONFIG_FILE.read_text())["prompt"]
    return "binary"


def available(timeout=2):
    try:
        with urllib.request.urlopen(f"{SEMIF_URL}/health", timeout=timeout) as response:
            return bool(json.loads(response.read()).get("ok"))
    except (urllib.error.URLError, OSError, ValueError):
        return False


def decide(description, prompt=None, timeout=300):
    """Return {"choice": "enough"|"not_enough", "p_enough", "option", "probabilities", "prompt", "seconds"}.
    Raises if the server is down."""
    prompt = prompt or default_prompt()
    question, options, enough_ids = PROMPTS[prompt]
    body = json.dumps({"state": {"incident_observations": description},
                       "question": question, "options": options}).encode()
    request = urllib.request.Request(f"{SEMIF_URL}/decide", data=body, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        result = json.loads(response.read())
    if "error" in result:
        raise RuntimeError(result["error"])
    probs = result["probabilities"]
    p_enough = float(sum(p for option, p in probs.items() if option in enough_ids))
    return {"choice": "enough" if p_enough >= 0.5 else "not_enough", "p_enough": p_enough,
            "option": result["choice"], "probabilities": probs, "prompt": prompt, "seconds": result.get("seconds")}


# Cross-incident verdict (multi-incident windows): does the evidence support ONE common root cause?
CORRELATION_QUESTION = ("Several incidents on a video-export platform started in the same time window. Given each "
                        "incident's evidence and the cross-incident checks (shared dependencies, change calendar, "
                        "blast radius, health of shared components): does the evidence support ONE common root cause?")
CORRELATION_OPTIONS = [
    {"id": "supported", "description": "Yes. One shared component or change explains every incident: the incidents "
                                       "use the same failing dependency, worker pool, release or config change, the "
                                       "timing lines up, and each incident's own evidence points to it."},
    {"id": "contradicted", "description": "No. The incidents have different causes: their evidence points to "
                                          "different components or changes, or the components they share are "
                                          "healthy."},
    {"id": "insufficient", "description": "Not yet. A common cause is plausible, but the key evidence is missing or "
                                          "unavailable (for example the health of the shared component or the "
                                          "failure rate per version)."},
]


def decide_correlation(evidence, timeout=300):
    """Return {"choice": "supported"|"contradicted"|"insufficient", "probabilities"}; raises if the server is down."""
    body = json.dumps({"state": {"cross_incident_evidence": evidence}, "question": CORRELATION_QUESTION,
                       "options": CORRELATION_OPTIONS}).encode()
    request = urllib.request.Request(f"{SEMIF_URL}/decide", data=body, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        result = json.loads(response.read())
    if "error" in result:
        raise RuntimeError(result["error"])
    return {"choice": result["choice"], "probabilities": result["probabilities"], "seconds": result.get("seconds")}
