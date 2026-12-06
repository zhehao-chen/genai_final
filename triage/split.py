"""Group split by scenario family (stage 2).

All snapshots of one incident, and all incidents of one scenario template, go to the
same split. Otherwise the test set would contain near-copies of training rows
(same template, different numbers) and the scores would be inflated.

Per triage direction there are 7 families -> 5 train / 1 val / 1 test, and 4 insufficient-only
families -> 2 / 1 / 1 (about 70/15/15 by family;
the exact 70/15/15 is not possible with whole families). The held-out families
are chosen on purpose to include the confusing patterns from the plan:
  * test  "release-but-capacity":          recent release, but both versions fail and workers are full
  * test  "storage-timeout-after-release":  recent release, but both versions fail and storage times out (demo case)
  * test  "config-push-with-release":       release and config push together, failures in one region
  * test  "regression-during-traffic-peak": traffic spike, but the new version is the one failing
  * test  "deploy-without-version-split":   a deploy happened but nobody has split by version -> insufficient
Training keeps related but different confusers (release-during-campaign, release-then-db-outage,
release-and-quota-change, deploy-with-equal-versions-only, regression-after-config-push,
release-with-storage-noise, backlog-but-storage-retries) and non-deployment families carry
unrelated deploys as noise, so "a deploy is mentioned" alone is not predictive.

Because one held-out family per class makes val/test scores noisy, model selection uses
grouped cross-validation on train+val (triage/cross_validate.py); test is used once at the end.

Run:  python -m triage.split
"""
import json
from collections import Counter

from .config import INCIDENTS_FILE, SPLITS_FILE

VAL_FAMILIES = ["oom-in-progressive-rollout", "worker-pool-shrunk", "regional-storage-outage",
                "secret-rotation", "backlog-without-worker-data"]
TEST_FAMILIES = ["regression-during-traffic-peak", "release-but-capacity", "storage-timeout-after-release",
                 "config-push-with-release", "deploy-without-version-split"]


def load_rows(path=INCIDENTS_FILE):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def split_of(family):
    if family in TEST_FAMILIES:
        return "test"
    if family in VAL_FAMILIES:
        return "val"
    return "train"


def load_split(name):
    """Rows of one split ('train', 'val' or 'test')."""
    families = set(json.loads(SPLITS_FILE.read_text())[name])
    return [r for r in load_rows() if r["scenario_family"] in families]


def main():
    rows = load_rows()
    families = sorted({r["scenario_family"] for r in rows})
    assignment = {name: [f for f in families if split_of(f) == name] for name in ("train", "val", "test")}
    SPLITS_FILE.write_text(json.dumps(assignment, indent=2))

    # Sanity checks: no incident or family in two splits.
    incident_split = {}
    for r in rows:
        s = split_of(r["scenario_family"])
        assert incident_split.setdefault(r["incident_id"], s) == s

    print(f"{'split':6s} {'families':>8s} {'incidents':>9s} {'rows':>5s}  label counts")
    for name, fams in assignment.items():
        part = [r for r in rows if r["scenario_family"] in fams]
        counts = Counter(r["triage_label"] for r in part)
        print(f"{name:6s} {len(fams):8d} {len({r['incident_id'] for r in part}):9d} {len(part):5d}  {dict(counts)}")
    print(f"Wrote {SPLITS_FILE}")


if __name__ == "__main__":
    main()
