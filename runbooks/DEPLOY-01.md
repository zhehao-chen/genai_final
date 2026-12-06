# DEPLOY-01 Transcode worker release regression

## When to use
A new transcode worker version was deployed shortly before failures started, and the failure rate of the new version is clearly higher than the old version. Old-version workers stay at the baseline failure rate while talking to the same storage and database.

## Verification steps
1. Compare failure rate by worker build (for example v2.31 vs v2.30) over the same time window.
2. Diff the release: codec library upgrades, encoder flags, memory limits, new upload code paths.
3. Check error signatures that only appear on new pods (stack traces, codec exceptions, crashes).
4. If the gap is confirmed, roll back or stop the rollout, then confirm the failure rate returns to baseline.

## Easily confused situations
If the old and new versions fail at the same rate, a rollback will not help: look at capacity or dependencies instead. Storage latency can rise because of a release (new upload code), but if the old version is healthy against the same storage, the release is still the first thing to check. High traffic can hide a regression: always split by version.

## Metrics to request
Failure rate by version; error logs grouped by version; rollout percentage and deploy time.
