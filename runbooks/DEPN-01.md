# DEPN-01 Object storage latency, timeouts and upload retries

## When to use
Object storage PUT/GET latency or error rate is abnormal: upload timeouts, 5xx responses, jobs stuck in upload retries. Typically both old and new worker versions are affected, and workers are not saturated (they are waiting on storage).

## Verification steps
1. Check storage latency (p50/p99) and error rate per region and per bucket.
2. Check the storage provider status page for regional degradation.
3. Look at job states: many jobs in RETRYING on the upload step means storage is the bottleneck.
4. Mitigate: fail over to another region or bucket, reduce retry storms with backoff, pause non-urgent uploads.

## Easily confused situations
A queue backlog with idle workers and upload retries is a storage problem, not capacity. A release just before the incident does not matter if both versions fail equally. 403 AccessDenied is a permission or credential configuration problem (CFG-02), not a storage outage. A storage outage can be limited to one region without any config change.

## Metrics to request
Storage latency and 5xx rate by region; retry counts per job; failure rate by version (to rule out a release).
