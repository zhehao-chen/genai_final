# CAP-01 Queue backlog with saturated transcode workers

## When to use
The export queue is growing (queue depth, median wait time) and transcode workers are at full capacity: CPU near 100%, all slots busy, autoscaler at max replicas. Failures come from jobs timing out while waiting.

## Verification steps
1. Confirm saturation: busy slots / total slots, CPU, autoscaler current vs max replicas.
2. Check the input mix: more long or high-resolution videos increase time per job.
3. Check whether an internal batch (backfill or re-encode job) is competing with user exports.
4. Mitigate: raise autoscaler limits, add capacity, pause batch jobs, prioritize interactive exports.

## Easily confused situations
A backlog with IDLE workers is not a capacity problem: jobs are probably stuck waiting on storage or another dependency (DEPN-01). A recent deploy where old and new versions fail equally under full load is still capacity, not a release regression.

## Metrics to request
Queue depth and wait time; worker busy slots and CPU; autoscaler limits; job duration distribution; batch job submissions.
