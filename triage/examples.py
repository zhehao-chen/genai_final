"""Example inputs for the demo (Streamlit presets and python -m triage.graph).

The three "Demo" snapshots follow the plan's storyline: the same incident at minute 5
(a release, nothing else), minute 8 (both versions fail, workers idle) and minute 10
(object storage times out). Text uses the simulator's phrasing; the handwritten examples
come from data/handwritten_test.jsonl. Inputs must be English (TF-IDF vocabulary and
bge-base-en are English).
"""
DEMO_ALERT = "Since 05:52, 30% of video export jobs are failing (baseline 1.2%)."
DEMO_CHANGE = "There was a worker deploy (v3.46) about 7 minutes before the alert."
DEMO_M8 = "Most transcode workers sit idle (24% busy). Both v3.45 and v3.46 workers fail at similar rates (30% vs 31.7%)."
DEMO_M10 = DEMO_M8 + " Uploads to object storage are timing out; timeout rate 34%."

EXAMPLES = {
    "Only the failure rate is known": {
        "alert": "Export failure rate went up from 1% to 9% over the last 10 minutes.", "changes": "", "logs": ""},
    "Demo, minute 5: a release, nothing else": {"alert": DEMO_ALERT, "changes": DEMO_CHANGE, "logs": ""},
    "Demo, minute 8: both versions fail, workers idle": {"alert": DEMO_ALERT, "changes": DEMO_CHANGE, "logs": DEMO_M8},
    "Demo, minute 10: object storage timeouts": {"alert": DEMO_ALERT, "changes": DEMO_CHANGE, "logs": DEMO_M10},
    "Plan walkthrough (free text)": {
        "alert": "The video export failure rate went up after the new release.",
        "changes": "New version released just before the failures started.",
        "logs": "Both the old and the new version are affected. The workers still have idle capacity. "
                "Object storage requests keep timing out."},
    "Capacity (handwritten)": {
        "alert": "Render jobs are piling up, 60k waiting.",
        "changes": "A creator challenge went viral an hour ago.",
        "logs": "Every worker shows 100% CPU and the HPA can't add more pods."},
    "Configuration (handwritten)": {
        "alert": "Only the EU cluster is failing exports.",
        "changes": "Someone edited the routing config at 16:02.",
        "logs": "US and APAC look fine."},
    "Deployment (handwritten)": {
        "alert": "Exports failing ~12% since 09:40.",
        "changes": "Worker 3.4 went out at 09:35.",
        "logs": "Split by build: 3.4 pods are at 31% errors, 3.3 pods under 1%."},
}


def combine(alert, changes, logs):
    """The classifier was trained on one description: alert first, then the other facts."""
    return " ".join(part.strip() for part in (alert, changes, logs) if part and part.strip())


# Test incidents with simulated telemetry for the agent loop: the app loads their FIRST snapshot
# and the tools read the rest of the incident from the simulator (triage/telemetry.py).
SIMULATED = {
    "Simulated with telemetry: storage timeout after a release (export-057)": "export-057",
    "Simulated with telemetry: a release, but capacity (export-033)": "export-033",
    "Simulated with telemetry: config push next to a release (export-097)": "export-097",
    "Simulated with telemetry: deploy, version data unavailable (export-117)": "export-117",
}


def first_snapshot(incident_id):
    import json
    from .config import INCIDENTS_FILE
    with open(INCIDENTS_FILE, encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            if row["incident_id"] == incident_id and row["snapshot_index"] == 1:
                return row["observations"]
    raise KeyError(incident_id)
