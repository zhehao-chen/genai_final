"""Simulated multi-incident time windows for cross-incident triage.

The platform has three export entry points that share some infrastructure:
  * mobile-export and web-export share the "tx-shared" worker pool, the "meta-main" metadata
    database and the partner publishing API;
  * api-export (enterprise) has its own pool "tx-enterprise" and database "meta-enterprise";
  * every incident writes to the object storage bucket of its region, "exports-<region>".

A window holds two incidents that started within a few minutes of each other. Each incident is a
normal simulated incident (a scenario family from data_gen) with a hidden state that the
per-incident agent loop can query. Ground truth per window:
  * common (5 windows): the incidents share the failing component: one regional bucket, one
    database, one release on the shared pool, one config push, one saturated pool;
  * independent (3): different causes; two of them share the triage direction but not the
    component, to catch "same direction, so same cause" reasoning;
  * unresolved (2): the evidence cannot settle it (dashboards down; a shared deploy whose
    per-version data is unavailable).
"""
import random
from functools import lru_cache

from . import telemetry
from .data_gen import FAMILIES, PHRASES, make_context

FAMILY = {f["id"]: f for f in FAMILIES}
SERVICES = {
    "mobile-export": {"label": "mobile app exports", "worker_pool": "tx-shared", "metadata_db": "meta-main",
                      "publish_api": "partner-publish"},
    "web-export": {"label": "web editor exports", "worker_pool": "tx-shared", "metadata_db": "meta-main",
                   "publish_api": "partner-publish"},
    "api-export": {"label": "enterprise API exports", "worker_pool": "tx-enterprise",
                   "metadata_db": "meta-enterprise", "publish_api": None},
}
COMPONENTS = ["object_storage", "metadata_db", "worker_pool", "worker_release", "config_change", "publish_api",
              "cdn", "none"]
ABNORMAL = {"object_storage": {"storage_latency_high", "storage_retries", "storage_errors"},
            "metadata_db": {"db_errors"}, "worker_pool": {"workers_saturated", "worker_count_drop"},
            "publish_api": {"publish_api_errors"}, "cdn": {"cdn_errors"}}
HEALTH_METRIC = {"object_storage": "object_storage", "metadata_db": "metadata_db", "worker_pool": "worker_utilization",
                 "publish_api": "publish_api", "cdn": "cdn"}

WINDOWS = [
    dict(id="W01", title="Mobile and web exports fail; storage trouble in eu-west-1", truth="common",
         component="object_storage", time=(14, 20), shared={"region": "eu-west-1", "l1": 6, "to": 31},
         incidents=[dict(service="mobile-export", family="storage-timeout-after-release", offset=0,
                         extra=["region_specific"]),
                    dict(service="web-export", family="backlog-but-storage-retries", offset=3,
                         extra=["region_specific", "storage_latency_high"])]),
    dict(id="W02", title="Mobile and web exports fail on job-state writes", truth="common", component="metadata_db",
         time=(9, 30), shared={"d": 5, "e": 22},
         incidents=[dict(service="mobile-export", family="metadata-db-errors", offset=0),
                    dict(service="web-export", family="metadata-db-errors", offset=2)]),
    dict(id="W03", title="Web and mobile exports fail in ap-southeast-1 after a flag change", truth="common",
         component="config_change", time=(12, 40),
         shared={"region": "ap-southeast-1", "cfg": "feature flag 'export_hdr_v2'", "tdep": "12:36"},
         incidents=[dict(service="web-export", family="feature-flag-region", offset=0),
                    dict(service="mobile-export", family="feature-flag-region", offset=4)]),
    dict(id="W04", title="Mobile and web exports fail after a worker release", truth="common",
         component="worker_release", time=(18, 30), shared={"new": "v4.12", "old": "v4.11", "tdep": "18:24"},
         incidents=[dict(service="mobile-export", family="worker-release-regression", offset=0),
                    dict(service="web-export", family="worker-release-regression", offset=2)]),
    dict(id="W05", title="Mobile and web exports time out during a campaign", truth="common",
         component="worker_pool", time=(20, 15), shared={"n": 120, "cpu": 99, "q1": 80000},
         incidents=[dict(service="mobile-export", family="campaign-traffic-spike", offset=0),
                    dict(service="web-export", family="autoscaler-at-max", offset=5)]),
    dict(id="W06", title="Mobile exports and enterprise API exports both report dependency errors", truth="independent",
         component="none", time=(10, 25),
         incidents=[dict(service="mobile-export", family="regional-storage-outage", offset=0,
                         ctx={"region": "eu-west-1"}),
                    dict(service="api-export", family="metadata-db-errors", offset=6, ctx={"region": "us-east-1"})]),
    dict(id="W07", title="Web exports and enterprise API exports fail in the same hour", truth="independent",
         component="none", time=(16, 20),
         incidents=[dict(service="web-export", family="worker-release-regression", offset=0,
                         ctx={"new": "v5.3", "old": "v5.2"}),
                    dict(service="api-export", family="tenant-quota-lowered", offset=7, ctx={"tenant": "enterprise"})]),
    dict(id="W08", title="Mobile exports slow down while enterprise exports fail on a canary", truth="independent",
         component="none", time=(19, 35),
         incidents=[dict(service="mobile-export", family="campaign-traffic-spike", offset=0),
                    dict(service="api-export", family="canary-regression", offset=4, ctx={"new": "v7.2", "old": "v7.1"})]),
    dict(id="W09", title="Mobile and web exports fail while dashboards are down", truth="unresolved",
         component="none", time=(3, 30),
         incidents=[dict(service="mobile-export", family="dashboards-down", offset=0),
                    dict(service="web-export", family="dashboards-down", offset=3)]),
    dict(id="W10", title="Mobile and web exports fail after a deploy; per-version data missing", truth="unresolved",
         component="none", time=(11, 45), shared={"new": "v8.4", "old": "v8.3", "tdep": "11:38"},
         incidents=[dict(service="mobile-export", family="deploy-without-version-split", offset=0),
                    dict(service="web-export", family="deploy-without-version-split", offset=2)]),
]


def _context(rng, family, window, spec):
    ctx = make_context(rng, family)
    hour, minute = window["time"]
    minute += spec["offset"]
    shared = {**window.get("shared", {}), **spec.get("ctx", {})}
    dmin = minute - int(shared["tdep"].split(":")[1]) if "tdep" in shared else ctx["dmin"]
    ctx.update(t0=f"{hour:02d}:{minute:02d}", tdep=f"{hour:02d}:{minute - dmin:02d}", dmin=dmin,
               tpage=f"{hour:02d}:{minute + 2:02d}", tcamp=f"{hour:02d}:{minute - 12:02d}")
    ctx.update(shared)
    return ctx


def _incident(window, spec):
    family = FAMILY[spec["family"]]
    rng = random.Random(f"{window['id']}-{spec['service']}")
    ctx = _context(rng, family, window, spec)
    signals = list(dict.fromkeys([s for step in family["steps"] for s in step] + spec.get("extra", [])))
    sentences = {s: rng.choice(PHRASES[s])(rng, ctx) for s in signals}
    first = ["err"] + [s for s in family["steps"][0] if s != "err"]
    incident_id = f"{window['id']}-{spec['service']}"
    world = {"family": family["id"], "primary": family["primary"], "runbooks": family["runbooks"], "ctx": ctx,
             "signals": signals, "sentences": sentences, "service": spec["service"]}
    description = f"[{SERVICES[spec['service']]['label']}] " + " ".join(sentences[s] for s in first)
    return {"incident_id": incident_id, "service": spec["service"], "started": ctx["t0"],
            "description": description, "world": world}


@lru_cache(maxsize=1)
def windows():
    """All windows with their incidents; registers the incidents' telemetry."""
    built = []
    for window in WINDOWS:
        incidents = [_incident(window, spec) for spec in window["incidents"]]
        telemetry.register_worlds({inc["incident_id"]: inc["world"] for inc in incidents})
        built.append({**{k: v for k, v in window.items() if k != "incidents"}, "incidents": incidents})
    return built


def get_window(window_id):
    return next(w for w in windows() if w["id"] == window_id)


# ---------------------------------------------------------------------------
# Cross-incident tools
# ---------------------------------------------------------------------------
def _deps(world):
    service = SERVICES[world["service"]]
    return {"object_storage": f"exports-{world['ctx']['region']}", "metadata_db": service["metadata_db"],
            "worker_pool": service["worker_pool"], "publish_api": service["publish_api"], "cdn": "global-cdn"}


def dependency_map(window):
    per_incident = {inc["incident_id"]: {"service": inc["service"], **_deps(inc["world"])} for inc in window["incidents"]}
    first = next(iter(per_incident.values()))
    shared = {c: v for c, v in first.items()
              if c != "service" and v and all(d[c] == v for d in per_incident.values())}
    return {"status": "ok", "dependencies": per_incident, "shared_by_all_incidents": shared}


def change_calendar(window):
    entries = {}
    for inc in window["incidents"]:
        world, ctx = inc["world"], inc["world"]["ctx"]
        pool = SERVICES[world["service"]]["worker_pool"]
        for signal in world["signals"]:
            change = {"deploy_worker": f"worker release {ctx['new']} (replacing {ctx['old']}) on pool {pool}",
                      "deploy_partial": f"staged rollout of worker build {ctx['new']} on pool {pool}",
                      "deploy_api": f"export-api release {ctx['new']} for {world['service']}",
                      "config_change": f"config change: {ctx['cfg']}"}.get(signal)
            if change:
                entries.setdefault((ctx["tdep"], change), []).append(world["service"])
    changes = [{"time": t, "change": c, "services": s} for (t, c), s in sorted(entries.items())]
    return {"status": "ok", "changes": changes or "No deploys or configuration changes in the window."}


def blast_radius(window):
    out = []
    for inc in window["incidents"]:
        signals, ctx = set(inc["world"]["signals"]), inc["world"]["ctx"]
        if signals & {"region_specific", "storage_errors"}:
            scope = f"only {ctx['region']}; other regions are normal"
        elif "tenant_specific" in signals:
            scope = f"only {ctx['tenant']} tenants"
        else:
            scope = "all regions and tenants"
        out.append({"incident": inc["incident_id"], "service": inc["service"], "started": ctx["t0"], "scope": scope})
    return {"status": "ok", "incidents": out}


def component_health(window, component):
    if component not in ABNORMAL:
        return {"status": "error", "reading": f"Unknown component. Choose one of: {', '.join(ABNORMAL)}."}
    instances = {}
    for inc in window["incidents"]:
        world = inc["world"]
        instance = _deps(world)[component]
        if not instance:
            continue
        rec = instances.setdefault(instance, {"instance": instance, "used_by": [], "status": "healthy", "evidence": []})
        rec["used_by"].append(inc["service"])
        if HEALTH_METRIC[component] in telemetry.UNAVAILABLE.get(world["family"], set()):
            rec["status"] = "unavailable" if rec["status"] == "healthy" else rec["status"]
            continue
        bad = [s for s in world["signals"] if s in ABNORMAL[component]]
        if bad:
            rec["status"] = "saturated" if component == "worker_pool" else "degraded"
            rec["evidence"].append(f"{inc['service']} (since {world['ctx']['t0']}): "
                                   + " ".join(world["sentences"][s] for s in bad))
    if not instances:
        return {"status": "ok", "reading": f"None of these services uses a {component}."}
    return {"status": "ok", "component": component, "instances": list(instances.values())}
