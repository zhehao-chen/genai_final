# CAP-03 Worker pool shrinkage and autoscaler limits

## When to use
Effective worker capacity dropped even though traffic is normal: nodes were evicted or spot instances reclaimed, pods are pending, or the autoscaler hit its max replica limit. The queue grows because there are fewer workers.

## Verification steps
1. Compare current worker count with the expected count; look for eviction, preemption or pending pods.
2. Check the autoscaler: current, desired and max replicas; cluster quota for CPU or GPU.
3. Move capacity to on-demand nodes or another zone; raise the max replica limit if safe.
4. Confirm the backlog drains after capacity is restored.

## Easily confused situations
A shrinking pool is a capacity issue, but pods crash-looping after a release are a deployment issue (DEPLOY-02). Check whether lost pods are all from one build.

## Metrics to request
Worker count over time; node events; autoscaler status; queue depth.
