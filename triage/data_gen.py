"""Generate simulated incidents for a video-export service (API -> queue -> transcode
workers -> object storage -> publish).

Design (see docs/PLAN.md, stage 1-2):
  * An incident belongs to a scenario family (a template such as
    "storage timeout right after a release").
  * Each incident has 3 early snapshots (minute ~5, ~8, ~10). Information
    accumulates: a later snapshot contains everything the earlier one did, plus more.
  * A snapshot is a set of *signals* (e.g. version_equal, storage_latency_high).
    Every signal has several paraphrases with random numbers, so the text varies.
  * The triage label is computed by ONE rule function, derive_label(), from the
    signals visible in that snapshot only. That keeps labels consistent with
    what the model sees: an early snapshot with only "failure rate went up" is
    insufficient_evidence even if the family later turns out to be a storage outage.

Run:  python -m triage.data_gen
"""
import json
import random
from collections import Counter

from .config import INCIDENTS_FILE, SEED

# ---------------------------------------------------------------------------
# 1. Signal groups used by the labeling rule
# ---------------------------------------------------------------------------
NEW_WORSE = {"version_new_worse", "canary_worse"}
DEP_ABNORMAL = {"storage_latency_high", "storage_retries", "storage_errors",
                "db_errors", "publish_api_errors", "cdn_errors"}
CFG_ERRORS = {"permission_errors", "quota_errors"}
SCOPED = {"region_specific", "tenant_specific"}
CFG_CHANGE = {"config_change"}
SATURATION = {"workers_saturated", "worker_count_drop"}
BACKLOG = {"queue_backlog"}

# "X is not available yet" sentences disappear once X becomes visible.
MISSING_RESOLVED_BY = {
    "missing_version": NEW_WORSE | {"version_equal"},
    "missing_worker": SATURATION | {"workers_idle"},
    "missing_dependency": DEP_ABNORMAL | {"storage_normal"},
}


def derive_label(signals):
    """Return (label, reason) given the signals visible in one snapshot.
    Order of rules = which evidence we trust most when several are present."""
    s = set(signals)
    if s & NEW_WORSE:
        return ("deployment_regression",
                "Failures are concentrated on the new version while the old version is healthy "
                "against the same dependencies, so the release is the first thing to check.")
    if s & CFG_ERRORS:
        return ("configuration_issue",
                "Permission or quota errors point to a configuration, quota or credential change.")
    if s & CFG_CHANGE and s & SCOPED:
        return ("configuration_issue",
                "A configuration change was made and failures are limited to one region or tenant group.")
    if s & DEP_ABNORMAL:
        return ("dependency_failure",
                "A downstream dependency (storage, database or third-party API) shows abnormal "
                "latency or errors, and nothing isolates the failure to one version.")
    if s & BACKLOG and s & SATURATION:
        return ("capacity_saturation",
                "The queue is backing up while workers are at (or have lost) capacity.")
    missing = []
    if not (s & (NEW_WORSE | {"version_equal"})):
        missing.append("per-version failure rate")
    if not (s & (SATURATION | {"workers_idle"})):
        missing.append("worker utilization")
    if not (s & (DEP_ABNORMAL | {"storage_normal"})):
        missing.append("dependency latency/errors")
    reason = "The visible signals do not single out one direction"
    if missing:
        reason += "; still missing: " + ", ".join(missing)
    return "insufficient_evidence", reason + "."


# ---------------------------------------------------------------------------
# 2. Paraphrases. Each entry is a function (rng, ctx) -> sentence.
# ---------------------------------------------------------------------------
def pct(x):
    return f"{x:g}"


PHRASES = {
    "still_failing": [
        lambda r, c: f"Update: failure rate still around {pct(c['peak'])}%, no new findings yet.",
        lambda r, c: "Status unchanged since the last update; investigation ongoing.",
    ],
    "err": [
        lambda r, c: f"Export failure rate rose from {pct(c['base'])}% to {pct(c['peak'])}% starting {c['t0']}.",
        lambda r, c: f"Since {c['t0']}, {pct(c['peak'])}% of video export jobs are failing (baseline {pct(c['base'])}%).",
        lambda r, c: f"Alert: export job error rate at {pct(c['peak'])}%, normally around {pct(c['base'])}%, first breached at {c['t0']}.",
        lambda r, c: f"Export success rate dropped to {pct(round(100 - c['peak'], 1))}% at {c['t0']}; the usual failure rate is {pct(c['base'])}%.",
        lambda r, c: f"{c['t0']} page: export failures up to {pct(c['peak'])}% from about {pct(c['base'])}%.",
    ],
    "deploy_worker": [
        lambda r, c: f"Worker release {c['new']} was deployed at {c['tdep']}.",
        lambda r, c: f"A new transcoding worker build ({c['new']}) rolled out at {c['tdep']}, replacing {c['old']}.",
        lambda r, c: f"Change log: transcode-worker {c['old']} -> {c['new']} at {c['tdep']}.",
        lambda r, c: f"There was a worker deploy ({c['new']}) about {c['dmin']} minutes before the alert.",
    ],
    "deploy_api": [
        lambda r, c: f"Export API {c['new']} was released at {c['tdep']}.",
        lambda r, c: f"Change log: export-api {c['old']} -> {c['new']} at {c['tdep']}.",
        lambda r, c: f"The API team shipped export-api {c['new']} at {c['tdep']}.",
    ],
    "deploy_partial": [
        lambda r, c: f"Worker build {c['new']} is being rolled out progressively (25% of pods) since {c['tdep']}.",
        lambda r, c: f"A staged rollout of {c['new']} started at {c['tdep']}; a quarter of the worker fleet runs it.",
    ],
    "no_deploy": [
        lambda r, c: "No deployments in the last 24 hours.",
        lambda r, c: "Change log shows no releases today.",
    ],
    "version_new_worse": [
        lambda r, c: f"Broken down by version, {c['new']} workers fail at {pct(c['peak2'])}% while {c['old']} workers stay at {pct(c['base'])}%.",
        lambda r, c: f"Failures are concentrated on {c['new']}; {c['old']} pods look healthy.",
        lambda r, c: f"Error rate by build: {c['new']} {pct(c['peak2'])}%, {c['old']} {pct(c['base'])}%.",
        lambda r, c: f"The new version has a much higher failure rate than the old one ({pct(c['peak2'])}% vs {pct(c['base'])}%).",
    ],
    "canary_worse": [
        lambda r, c: f"Errors are concentrated in the canary pool running {c['new']}; the stable pool is normal.",
        lambda r, c: f"Only the canary slice ({c['new']}) shows elevated failures, {pct(c['peak2'])}% vs {pct(c['base'])}% on stable.",
    ],
    "version_equal": [
        lambda r, c: f"Both {c['old']} and {c['new']} workers fail at similar rates ({pct(c['peak'])}% vs {pct(c['peak3'])}%).",
        lambda r, c: "Breaking down by version shows no difference: old and new builds are equally affected.",
        lambda r, c: f"Failure rate is the same on {c['old']} and {c['new']} pods.",
        lambda r, c: "Rolling back is unlikely to help: the previous version fails just as often.",
    ],
    "queue_backlog": [
        lambda r, c: f"Export queue depth grew from {c['q0']} to {c['q1']} jobs.",
        lambda r, c: f"Median queue wait time increased from {c['w0']} s to {c['w1']} min.",
        lambda r, c: f"Job backlog is building: {c['q1']} jobs pending, wait time up to {c['w1']} min.",
        lambda r, c: f"Queue latency is climbing; {c['q1']} export tasks are waiting to be picked up.",
    ],
    "workers_saturated": [
        lambda r, c: f"All {c['n']} transcode workers are busy; CPU utilization is at {c['cpu']}%.",
        lambda r, c: f"Worker pool is at full capacity ({c['n']}/{c['n']} busy) and the autoscaler is at max replicas.",
        lambda r, c: f"Worker CPU is pinned near {c['cpu']}% across the fleet with no free slots.",
    ],
    "workers_idle": [
        lambda r, c: f"Worker utilization is only {c['util']}%; many workers are idle.",
        lambda r, c: f"Workers are not saturated: CPU around {c['util']}%, plenty of free slots.",
        lambda r, c: f"Most transcode workers sit idle ({c['util']}% busy).",
        lambda r, c: f"Worker CPU and memory look normal ({c['util']}%).",
    ],
    "worker_count_drop": [
        lambda r, c: f"The worker pool shrank from {c['n']} to {c['n2']} pods after a node pool eviction.",
        lambda r, c: f"{c['n'] - c['n2']} worker nodes were lost to spot instance reclamation; only {c['n2']} remain.",
    ],
    "traffic_spike": [
        lambda r, c: f"Incoming export requests are {c['k']}x the normal rate (a marketing campaign started at {c['tcamp']}).",
        lambda r, c: f"Request volume spiked to {c['k']}x baseline.",
        lambda r, c: f"Traffic is unusually high: {c['k']}x the usual exports per minute.",
    ],
    "backfill_job": [
        lambda r, c: f"An internal backfill job submitted {c['m']}k extra export tasks at {c['tcamp']}.",
        lambda r, c: f"A re-encode batch for old videos ({c['m']}k jobs) was enqueued at {c['tcamp']}.",
    ],
    "traffic_normal": [
        lambda r, c: "Incoming request volume is normal.",
        lambda r, c: "Traffic is at its usual level for this time of day.",
    ],
    "storage_latency_high": [
        lambda r, c: f"Object storage PUT p99 latency rose from {c['l0']} ms to {c['l1']} s.",
        lambda r, c: f"Uploads to object storage are timing out; timeout rate {c['to']}%.",
        lambda r, c: "Storage client logs show repeated 'upload timeout' errors.",
        lambda r, c: f"Object storage request latency jumped to {c['l1']} s at p99.",
    ],
    "storage_retries": [
        lambda r, c: "Tasks are stuck retrying uploads to object storage.",
        lambda r, c: "Many jobs are in RETRYING state on the storage upload step.",
        lambda r, c: f"Jobs spend most of their time in storage upload retries (avg {c['rt']} retries per job).",
    ],
    "storage_errors": [
        lambda r, c: f"Object storage in {c['region']} returns 5xx errors for {c['e']}% of requests.",
        lambda r, c: f"The storage provider status page reports degraded service in {c['region']}.",
    ],
    "storage_normal": [
        lambda r, c: "Object storage request latency shows no obvious change.",
        lambda r, c: "Object storage latency and error rate are normal.",
        lambda r, c: "Storage dashboards look healthy.",
    ],
    "db_errors": [
        lambda r, c: f"Metadata database connection errors increased; p99 query latency is {c['d']} s.",
        lambda r, c: "Logs show 'too many connections' from the job metadata DB.",
        lambda r, c: f"Job state updates to the metadata DB are timing out ({c['e']}% of writes).",
    ],
    "publish_api_errors": [
        lambda r, c: f"The downstream publishing API returns HTTP 503 for {c['e']}% of calls.",
        lambda r, c: "Publish step failures: the third-party platform API is timing out.",
        lambda r, c: "Exports finish transcoding but fail at the publish step with upstream 5xx errors.",
    ],
    "cdn_errors": [
        lambda r, c: f"Fetching source media from the CDN is slow (p99 {c['l1']} s) and often times out.",
        lambda r, c: "Workers log 'source download timeout' when pulling input clips from the CDN.",
    ],
    "config_change": [
        lambda r, c: f"A config change at {c['tdep']} updated the {c['cfg']}.",
        lambda r, c: f"Config push at {c['tdep']}: {c['cfg']} modified.",
        lambda r, c: f"Ops changed the {c['cfg']} at {c['tdep']}.",
    ],
    "region_specific": [
        lambda r, c: f"Failures are limited to {c['region']}; other regions are normal.",
        lambda r, c: f"Only users routed to {c['region']} are affected.",
        lambda r, c: f"The error spike is in {c['region']} only.",
    ],
    "all_regions": [
        lambda r, c: "All regions are affected similarly.",
        lambda r, c: "The failure spike is global, not tied to one region.",
    ],
    "tenant_specific": [
        lambda r, c: f"Only {c['tenant']} tenants are affected.",
        lambda r, c: f"Errors are concentrated in {c['tenant']} accounts; other tenants are fine.",
    ],
    "permission_errors": [
        lambda r, c: "Logs show 403 AccessDenied on storage writes.",
        lambda r, c: "Upload calls fail with 401 Unauthorized / invalid credentials.",
        lambda r, c: "Workers get 'permission denied' when writing output files.",
    ],
    "quota_errors": [
        lambda r, c: "Logs show 429 'quota exceeded' responses from the export API.",
        lambda r, c: "Jobs are rejected with 'tenant export quota exceeded'.",
    ],
    "worker_restarts": [
        lambda r, c: "Some worker pods are restarting with OOMKilled.",
        lambda r, c: f"{c['oom']} worker pods restarted in the last 5 minutes (OOMKilled).",
    ],
    "missing_version": [
        lambda r, c: "Per-version metrics are not available yet.",
        lambda r, c: "Nobody has split the error rate by version yet.",
    ],
    "missing_worker": [
        lambda r, c: "Worker dashboards are still loading.",
        lambda r, c: "No worker utilization data yet.",
    ],
    "missing_dependency": [
        lambda r, c: "Dependency dashboards have not been checked yet.",
        lambda r, c: "No storage or database metrics have been reviewed so far.",
    ],
    "noise": [
        lambda r, c: "Customer support reports users seeing 'export failed'.",
        lambda r, c: f"On-call was paged at {c['tpage']}.",
        lambda r, c: "Generic 'export failed' errors appear in logs with no extra detail.",
        lambda r, c: "Both mobile and desktop clients are affected.",
        lambda r, c: "Several creators complained on social media about failed exports.",
    ],
}

# Signals that are only "context" (never used by the rule) are fine to add as noise.
CONTEXT_ONLY = {"err", "deploy_worker", "deploy_api", "deploy_partial", "no_deploy",
                "traffic_spike", "backfill_job", "traffic_normal", "all_regions",
                "worker_restarts", "missing_version", "missing_worker", "missing_dependency", "noise",
                "still_failing"}

# ---------------------------------------------------------------------------
# 3. Scenario families. steps[i] = signals that become visible at snapshot i.
#    optional = signals that MAY appear at a random later snapshot (must not change
#    the family's intended evidence; derive_label() decides the label anyway).
# ---------------------------------------------------------------------------
FAMILIES = [
    # ---- deployment regression -------------------------------------------------
    dict(id="worker-release-regression", primary="deployment_regression", runbooks=["DEPLOY-01"],
         steps=[["err", "deploy_worker"], ["version_new_worse"], ["storage_normal", "workers_idle"]],
         optional={"noise": 0.4, "missing_version": 0.3}),
    dict(id="canary-regression", primary="deployment_regression", runbooks=["DEPLOY-02"],
         steps=[["err"], ["deploy_partial", "missing_version"], ["canary_worse"]],
         optional={"noise": 0.4, "storage_normal": 0.4}),
    dict(id="api-release-bad-request", primary="deployment_regression", runbooks=["DEPLOY-03"],
         steps=[["err", "deploy_api"], ["traffic_normal"], ["version_new_worse"]],
         optional={"noise": 0.4, "workers_idle": 0.4}),
    dict(id="release-with-storage-noise", primary="deployment_regression", runbooks=["DEPLOY-01"],
         steps=[["err", "deploy_worker"], ["storage_latency_high"], ["version_new_worse"]],
         optional={"noise": 0.3}),
    dict(id="regression-during-traffic-peak", primary="deployment_regression", runbooks=["DEPLOY-01"],
         steps=[["err", "traffic_spike"], ["deploy_worker", "workers_idle"], ["version_new_worse"]],
         optional={"noise": 0.3}),
    dict(id="oom-in-progressive-rollout", primary="deployment_regression", runbooks=["DEPLOY-02"],
         steps=[["err", "worker_restarts"], ["deploy_partial"], ["canary_worse", "traffic_normal"]],
         optional={"noise": 0.3, "missing_dependency": 0.3}),
    dict(id="regression-after-config-push", primary="deployment_regression", runbooks=["DEPLOY-01"],
         cfg="export preset config",
         steps=[["err", "deploy_worker", "config_change"], ["all_regions"], ["version_new_worse"]],
         optional={"noise": 0.3}),
    # ---- capacity saturation ---------------------------------------------------
    dict(id="campaign-traffic-spike", primary="capacity_saturation", runbooks=["CAP-02"],
         steps=[["err", "traffic_spike"], ["queue_backlog"], ["workers_saturated"]],
         optional={"noise": 0.4, "no_deploy": 0.4}),
    dict(id="release-but-capacity", primary="capacity_saturation", runbooks=["CAP-01", "CAP-02"],
         steps=[["err", "deploy_worker"], ["version_equal", "queue_backlog"], ["workers_saturated", "traffic_spike"]],
         optional={"noise": 0.3, "storage_normal": 0.4}),
    dict(id="autoscaler-at-max", primary="capacity_saturation", runbooks=["CAP-03"],
         steps=[["err", "queue_backlog"], ["workers_saturated"], ["storage_normal"]],
         optional={"noise": 0.4, "missing_version": 0.3, "worker_count_drop": 0.4}),
    dict(id="worker-pool-shrunk", primary="capacity_saturation", runbooks=["CAP-03"],
         steps=[["err", "traffic_normal"], ["queue_backlog"], ["worker_count_drop"]],
         optional={"noise": 0.4, "no_deploy": 0.4}),
    dict(id="long-video-mix", primary="capacity_saturation", runbooks=["CAP-01"],
         steps=[["err", "queue_backlog"], ["missing_worker", "storage_normal"], ["workers_saturated"]],
         optional={"noise": 0.4, "all_regions": 0.3}),
    dict(id="backfill-floods-queue", primary="capacity_saturation", runbooks=["CAP-01", "CAP-02"],
         steps=[["err", "backfill_job"], ["queue_backlog"], ["workers_saturated", "version_equal"]],
         optional={"noise": 0.3}),
    dict(id="release-during-campaign", primary="capacity_saturation", runbooks=["CAP-02"],
         steps=[["err", "deploy_api", "traffic_spike"], ["queue_backlog", "version_equal"], ["workers_saturated"]],
         optional={"noise": 0.3}),
    # ---- dependency failure ----------------------------------------------------
    dict(id="storage-timeout-after-release", primary="dependency_failure", runbooks=["DEPN-01"],
         steps=[["err", "deploy_worker"], ["version_equal", "workers_idle"], ["storage_latency_high"]],
         optional={"noise": 0.3}),
    dict(id="backlog-but-storage-retries", primary="dependency_failure", runbooks=["DEPN-01"],
         steps=[["err", "queue_backlog"], ["workers_idle"], ["storage_retries"]],
         optional={"noise": 0.3, "no_deploy": 0.4, "storage_latency_high": 0.5, "storage_errors": 0.4}),
    dict(id="metadata-db-errors", primary="dependency_failure", runbooks=["DEPN-02"],
         steps=[["err", "missing_dependency"], ["db_errors"], ["storage_normal", "workers_idle"]],
         optional={"noise": 0.4, "region_specific": 0.5}),
    dict(id="publish-api-outage", primary="dependency_failure", runbooks=["DEPN-03"],
         steps=[["err"], ["publish_api_errors"], ["workers_idle", "no_deploy"]],
         optional={"noise": 0.4}),
    dict(id="regional-storage-outage", primary="dependency_failure", runbooks=["DEPN-01"],
         steps=[["err", "region_specific"], ["no_deploy"], ["storage_errors"]],
         optional={"noise": 0.3}),
    dict(id="cdn-source-fetch-slow", primary="dependency_failure", runbooks=["DEPN-03"],
         steps=[["err", "all_regions"], ["workers_idle"], ["cdn_errors", "storage_normal"]],
         optional={"noise": 0.3, "deploy_api": 0.2}),
    dict(id="release-then-db-outage", primary="dependency_failure", runbooks=["DEPN-02"],
         steps=[["err", "deploy_worker"], ["db_errors"], ["version_equal"]],
         optional={"noise": 0.3, "workers_idle": 0.4}),
    # ---- configuration issue ---------------------------------------------------
    dict(id="tenant-quota-lowered", primary="configuration_issue", runbooks=["CFG-01"], cfg="per-tenant export quota",
         steps=[["err", "tenant_specific"], ["quota_errors"], ["config_change"]],
         optional={"noise": 0.4}),
    dict(id="iam-policy-region", primary="configuration_issue", runbooks=["CFG-02"], cfg="bucket access policy",
         steps=[["err", "region_specific"], ["permission_errors"], ["config_change"]],
         optional={"noise": 0.3}),
    dict(id="feature-flag-region", primary="configuration_issue", runbooks=["CFG-03"], cfg="feature flag 'export_hdr_v2'",
         steps=[["err", "config_change"], ["region_specific"], ["version_equal"]],
         optional={"noise": 0.3, "storage_normal": 0.3}),
    dict(id="config-push-with-release", primary="configuration_issue", runbooks=["CFG-03"], cfg="region routing table",
         steps=[["err", "deploy_worker", "config_change"], ["version_equal", "region_specific"], ["storage_normal"]],
         optional={"noise": 0.3}),
    dict(id="tenant-permission-change", primary="configuration_issue", runbooks=["CFG-02"], cfg="tenant output bucket permissions",
         steps=[["err"], ["tenant_specific"], ["permission_errors"]],
         optional={"noise": 0.4, "no_deploy": 0.3}),
    dict(id="secret-rotation", primary="configuration_issue", runbooks=["CFG-02"], cfg="storage credentials secret",
         steps=[["err", "all_regions"], ["permission_errors"], ["config_change", "storage_normal"]],
         optional={"noise": 0.3}),
    dict(id="release-and-quota-change", primary="configuration_issue", runbooks=["CFG-01"], cfg="per-tenant export quota",
         steps=[["err", "deploy_worker"], ["tenant_specific", "version_equal"], ["quota_errors", "config_change"]],
         optional={"noise": 0.3}),
    # ---- never enough evidence --------------------------------------------------
    dict(id="dashboards-down", primary="insufficient_evidence", runbooks=["GEN-01"],
         steps=[["err"], ["noise"], ["missing_worker", "missing_dependency"]],
         optional={"missing_version": 0.4}),
    dict(id="deploy-without-version-split", primary="insufficient_evidence", runbooks=["GEN-01"],
         steps=[["err", "deploy_worker"], ["missing_version"], ["noise", "traffic_normal"]],
         optional={"missing_worker": 0.4}),
    dict(id="deploy-with-equal-versions-only", primary="insufficient_evidence", runbooks=["GEN-01"],
         steps=[["err", "deploy_worker"], ["version_equal"], ["noise", "missing_dependency"]],
         optional={"missing_worker": 0.4}),
    dict(id="backlog-without-worker-data", primary="insufficient_evidence", runbooks=["GEN-01"],
         steps=[["err", "queue_backlog"], ["missing_worker"], ["no_deploy", "noise"]],
         optional={"missing_dependency": 0.4}),
]


# ---------------------------------------------------------------------------
# 4. Generation
# ---------------------------------------------------------------------------
# Deploys happen all the time. An unrelated deploy is added to non-deployment families
# so that "a deploy is mentioned" alone does not predict deployment_regression.
DEPLOY_DISTRACTOR_P = 0.35
DEPLOY_SIGNALS = {"deploy_worker", "deploy_api", "deploy_partial", "no_deploy"}


def mentions_deploy(family):
    return any(sig in DEPLOY_SIGNALS for step in family["steps"] for sig in step) or \
        any(sig in DEPLOY_SIGNALS for sig in family.get("optional", {}))


REGIONS = ["us-east-1", "eu-west-1", "ap-southeast-1", "us-west-2"]
TENANTS = ["enterprise", "education", "free-tier", "agency"]


def make_context(rng, family):
    hour, minute = rng.randint(0, 23), rng.randint(16, 55)
    major, minor = rng.randint(2, 5), rng.randint(10, 60)
    base = rng.choice([0.5, 0.8, 1, 1.2, 1.5, 2])
    peak = rng.choice([6, 8, 10, 12, 15, 18, 22, 25, 30])
    dmin = rng.randint(2, 15)
    n = rng.choice([40, 60, 80, 120, 200])
    return {
        "t0": f"{hour:02d}:{minute:02d}",
        "tdep": f"{hour:02d}:{minute - dmin:02d}",
        "tcamp": f"{hour:02d}:{max(minute - rng.randint(5, 20), 0):02d}",
        "tpage": f"{hour:02d}:{minute + 2:02d}",
        "dmin": dmin,
        "new": f"v{major}.{minor}", "old": f"v{major}.{minor - 1}",
        "base": base, "peak": peak,
        "peak2": round(peak * rng.uniform(1.5, 3), 1), "peak3": round(peak * rng.uniform(0.85, 1.15), 1),
        "q0": rng.choice([200, 500, 1000, 2000]), "q1": rng.choice([15000, 30000, 40000, 80000]),
        "w0": rng.choice([3, 5, 8]), "w1": rng.choice([4, 6, 10, 20]),
        "n": n, "n2": n // rng.choice([2, 3]), "cpu": rng.randint(94, 100), "util": rng.randint(20, 55),
        "k": rng.choice([2, 3, 4, 5]), "m": rng.choice([20, 50, 120]),
        "l0": rng.choice([80, 120, 150]), "l1": rng.choice([2, 4, 6, 9]), "to": rng.randint(10, 40),
        "rt": rng.randint(3, 8), "e": rng.randint(5, 45), "d": rng.choice([2, 3, 5]),
        "oom": rng.randint(4, 30),
        "region": rng.choice(REGIONS), "tenant": rng.choice(TENANTS),
        "cfg": family.get("cfg", "export service configuration"),
    }


def generate(n_per_family=4, seed=SEED, with_worlds=False):
    """Return the snapshot rows; with_worlds=True also returns, per incident, its hidden state
    (family, random context, every signal and its sentence) for the simulated telemetry tools of
    the agent loop (triage/telemetry.py). Recording it does not change the random sequence."""
    rng = random.Random(seed)
    rows, counter, worlds = [], 0, {}
    for family in FAMILIES:
        for _ in range(n_per_family):
            counter += 1
            ctx = make_context(rng, family)
            steps = [list(step) for step in family["steps"]]
            # Variation in how fast information arrives: in some incidents the team finds
            # the key signal earlier (step 3 -> step 2, and sometimes step 2 -> step 1).
            if rng.random() < 0.5 and steps[2]:
                steps[1].append(steps[2].pop(0))
            if rng.random() < 0.25 and steps[1]:
                steps[0].append(steps[1].pop(0))
            if (family["primary"] != "deployment_regression" and not mentions_deploy(family)
                    and rng.random() < DEPLOY_DISTRACTOR_P):
                steps[0].append(rng.choice(["deploy_worker", "deploy_worker", "deploy_api"]))
            for sig, prob in family.get("optional", {}).items():
                if rng.random() < prob:
                    steps[rng.randint(1, 2)].append(sig)
            for i in (1, 2):  # a snapshot that adds no new fact gets a status-update sentence
                if not steps[i]:
                    steps[i].append("still_failing")
            # Pick ONE paraphrase per signal per incident, so the same fact reads the
            # same way across that incident's snapshots (as in a real incident channel).
            sentences = {sig: rng.choice(PHRASES[sig])(rng, ctx) for step in steps for sig in step}
            worlds[f"export-{counter:03d}"] = {
                "family": family["id"], "primary": family["primary"], "runbooks": family["runbooks"],
                "ctx": ctx, "signals": list(dict.fromkeys(sig for step in steps for sig in step)),
                "sentences": sentences}
            minutes = [rng.randint(3, 5), rng.randint(6, 8), rng.randint(9, 10)]
            visible, order = [], []
            for i, step in enumerate(steps):
                new = [sig for sig in step if sig not in visible]
                rng.shuffle(new)
                visible += new
                # A snapshot is the CURRENT state of knowledge: once a metric is visible,
                # drop the earlier "that metric isn't available yet" sentence.
                visible = [sig for sig in visible
                           if not (sig in MISSING_RESOLVED_BY and set(visible) & MISSING_RESOLVED_BY[sig])]
                # Keep the alert sentence first; later facts appended in arrival order.
                order = ["err"] + [sig for sig in visible if sig != "err"] if "err" in visible else visible
                label, reason = derive_label(visible)
                rows.append({
                    "incident_id": f"export-{counter:03d}",
                    "scenario_family": family["id"],
                    "family_primary_label": family["primary"],
                    "snapshot_index": i + 1,
                    "snapshot_minute": minutes[i],
                    "observations": " ".join(sentences[sig] for sig in order),
                    "signals": list(order),
                    "triage_label": label,
                    "expected_runbook_ids": expected_runbooks(family, label, visible),
                    "label_reason": reason,
                    "source": "simulated",
                })
    return (rows, worlds) if with_worlds else rows


def expected_runbooks(family, label, signals):
    """Runbooks that a correct triage should surface for THIS snapshot."""
    if label == family["primary"]:
        return family["runbooks"]
    if label == "insufficient_evidence":
        return ["GEN-01"]
    # Label differs from the family's final direction (e.g. a deployment family whose
    # first snapshot shows only storage latency): use the runbook for the visible evidence.
    s = set(signals)
    if label == "dependency_failure":
        if s & {"db_errors"}:
            return ["DEPN-02"]
        if s & {"publish_api_errors", "cdn_errors"}:
            return ["DEPN-03"]
        return ["DEPN-01"]
    if label == "configuration_issue":
        return ["CFG-01"] if "quota_errors" in s else ["CFG-02"] if "permission_errors" in s else ["CFG-03"]
    if label == "capacity_saturation":
        return ["CAP-03"] if "worker_count_drop" in s else ["CAP-01"]
    return ["DEPLOY-01"]


def main():
    rows = generate()
    INCIDENTS_FILE.parent.mkdir(parents=True, exist_ok=True)
    with INCIDENTS_FILE.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"Wrote {len(rows)} snapshots from {len({r['incident_id'] for r in rows})} incidents "
          f"({len(FAMILIES)} families) to {INCIDENTS_FILE}")
    print("Label distribution:", dict(Counter(r["triage_label"] for r in rows)))


if __name__ == "__main__":
    main()
