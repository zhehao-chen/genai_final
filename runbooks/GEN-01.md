# GEN-01 First 10 minutes: collect the signals that decide the triage direction

## When to use
Use this when the only clear signal is that the export failure rate went up, and it is not yet known whether the cause is a release, capacity, a downstream dependency or a configuration change. Typical alert: "export failure rate rose from 1% to 12%", with no breakdown yet.

## Verification steps
1. Split the failure rate by worker and API version (old vs new build). A large gap points to a release regression.
2. Check queue depth, queue wait time and worker utilization. A growing backlog with saturated workers points to capacity.
3. Check latency and error rate of object storage, the metadata database, the CDN and the publishing API.
4. List configuration, quota, feature-flag and credential changes in the last hour, and check whether failures are limited to one region or tenant group.
5. Look at the error types in logs: timeouts, 403/401, 429, 5xx, OOMKilled.

## Easily confused situations
A deploy that happened shortly before the alert is not proof of a release regression. A growing queue alone does not prove a capacity problem: workers may be idle and waiting on a slow dependency.

## Metrics to request
Per-version failure rate; worker CPU and busy slots; queue depth and wait time; storage/DB/third-party latency and error rate; recent config changes; region and tenant breakdown.
