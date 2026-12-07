"""Simulated telemetry for the agent loop: the dashboards and release records an on-call
engineer would check.

Every simulated incident has a hidden state (triage/data_gen.py generate(with_worlds=True)).
The agent starts from an early snapshot and queries metrics or release records; readings come
from that hidden state, written with the generator's own sentences and numbers, so they agree
with the incident description. Facts the incident never mentions are filled in consistently
with its scenario (for example, storage is healthy in a capacity incident). In the
insufficient-evidence scenarios some data is unavailable, so the agent has to ask the user or
explain the gap. Free-text incidents have no telemetry connected.
"""
from functools import lru_cache

from .data_gen import FAMILIES, PHRASES, derive_label, generate

METRICS = {
    "failure_rate_by_version": "failure rate of the old vs the new worker or API version",
    "worker_utilization": "transcode worker CPU, busy slots, autoscaler state and pool size",
    "queue": "export queue depth and wait time",
    "object_storage": "object storage latency, error rate and upload retries",
    "metadata_db": "metadata database latency and connection errors",
    "cdn": "CDN latency for source media downloads",
    "publish_api": "error rate of the third-party publishing API",
    "failure_breakdown": "failure rate by region and tenant tier",
    "error_types": "top error types in the export logs",
}
METRIC_SIGNALS = {   # generator signals that answer each metric
    "failure_rate_by_version": ["version_new_worse", "canary_worse", "version_equal"],
    "worker_utilization": ["workers_saturated", "worker_count_drop", "workers_idle"],
    "queue": ["queue_backlog"],
    "object_storage": ["storage_latency_high", "storage_retries", "storage_errors", "storage_normal"],
    "metadata_db": ["db_errors"],
    "cdn": ["cdn_errors"],
    "publish_api": ["publish_api_errors"],
    "failure_breakdown": ["region_specific", "tenant_specific", "all_regions"],
    "error_types": ["permission_errors", "quota_errors", "worker_restarts"],
}
RELEASE_SIGNALS = ["deploy_worker", "deploy_api", "deploy_partial", "config_change"]
UNAVAILABLE = {      # what the insufficient-evidence scenarios cannot provide
    "dashboards-down": set(METRICS),
    "deploy-without-version-split": {"failure_rate_by_version"},
    "backlog-without-worker-data": {"worker_utilization"},
}
NO_TELEMETRY = "No telemetry is connected for this incident."
FAMILY = {f["id"]: f for f in FAMILIES}
NORMAL_TEXT = {
    "queue": "Queue depth and wait time are normal.",
    "metadata_db": "Metadata database latency and connections are normal.",
    "cdn": "CDN download latency is normal.",
    "publish_api": "The publishing API error rate is normal.",
}


EXTRA_WORLDS = {}   # incidents of the multi-incident windows (triage/windows.py)


@lru_cache(maxsize=1)
def worlds():
    return generate(with_worlds=True)[1]


def register_worlds(new_worlds):
    EXTRA_WORLDS.update(new_worlds)


def get_world(incident_id):
    return EXTRA_WORLDS.get(incident_id) or worlds().get(incident_id)


def _render(signal, world):
    if signal in world["sentences"]:
        return world["sentences"][signal]
    return PHRASES[signal][0](None, world["ctx"])   # deterministic phrasing, the incident's numbers


def _default_signal(metric, world):
    """The reading of a metric the incident never mentions, consistent with its scenario."""
    sigs, primary = set(world["signals"]), world["primary"]
    if metric == "failure_rate_by_version":
        if not sigs & set(RELEASE_SIGNALS[:3]):
            return None
        return "version_new_worse" if primary == "deployment_regression" else "version_equal"
    if metric == "worker_utilization":
        return "workers_saturated" if primary == "capacity_saturation" else "workers_idle"
    if metric == "queue":
        return "queue_backlog" if primary == "capacity_saturation" else None
    if metric == "object_storage":
        return "storage_normal"
    if metric == "failure_breakdown":
        return "all_regions"
    return None


def _error_types_text(world):
    sigs, primary = set(world["signals"]), world["primary"]
    if primary == "deployment_regression":
        return "Failing jobs on the new build mostly end with codec exceptions and worker crashes."
    if primary == "capacity_saturation":
        return "Most failures are jobs that timed out while waiting in the queue."
    if primary == "dependency_failure":
        if "db_errors" in sigs:
            return "Most failures are 'too many connections' errors when writing job state."
        if "publish_api_errors" in sigs:
            return "Most failures are 5xx responses at the publish step."
        if "cdn_errors" in sigs:
            return "Most failures are source download timeouts from the CDN."
        return "Most failures are upload timeouts and 5xx responses from object storage."
    if primary == "configuration_issue":
        return "Failures started right after the configuration change."
    return "The logs only show generic 'export failed' errors."


def query_metric(world, metric):
    """Return {"metric", "status": "ok"|"unavailable", "reading", "signals"} (signals: internal)."""
    if metric not in METRICS:
        return {"metric": metric, "status": "error", "reading": f"Unknown metric. Choose one of: {', '.join(METRICS)}.",
                "signals": []}
    if world is None:
        return {"metric": metric, "status": "unavailable", "reading": NO_TELEMETRY, "signals": []}
    if metric in UNAVAILABLE.get(world["family"], set()):
        return {"metric": metric, "status": "unavailable", "reading": "This dashboard is unavailable right now.",
                "signals": []}
    present = [s for s in METRIC_SIGNALS[metric] if s in world["signals"]]
    if not present and (default := _default_signal(metric, world)):
        present = [default]
    parts = [_render(s, world) for s in present]
    if metric == "error_types" and not ({"permission_errors", "quota_errors"} & set(present)):
        parts.append(_error_types_text(world))
    if metric == "failure_rate_by_version" and not present:
        parts = [f"Only {world['ctx']['old']} is running; there was no version change in the last 24 hours."]
    if not parts:
        parts = [NORMAL_TEXT.get(metric, "No anomaly.")]
    return {"metric": metric, "status": "ok", "reading": " ".join(parts), "signals": present}


def query_release_records(world):
    if world is None:
        return {"status": "unavailable", "reading": NO_TELEMETRY, "signals": []}
    present = [s for s in RELEASE_SIGNALS if s in world["signals"]]
    reading = " ".join(_render(s, world) for s in present) or "No deploys or configuration changes in the last 24 hours."
    return {"status": "ok", "reading": reading, "signals": present}


def world_label(world, initial_signals=()):
    """The direction a complete investigation can establish: the labeling rule applied to the
    snapshot plus everything the available tools reveal."""
    signals = set(initial_signals)
    for metric in METRICS:
        signals.update(query_metric(world, metric)["signals"])
    signals.update(query_release_records(world)["signals"])
    return derive_label(signals)[0]
