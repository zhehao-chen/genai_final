# CAP-02 Traffic spikes and campaign surges

## When to use
Incoming export requests are several times the normal rate (marketing campaign, viral trend, holiday) or an internal batch submitted many jobs, and the queue and workers cannot keep up.

## Verification steps
1. Compare requests per minute with the same time last week.
2. Identify the source: campaign, specific region, a single large tenant, or an internal backfill.
3. Apply admission control or rate limiting for non-interactive traffic; prioritize paying or interactive users.
4. Scale out workers ahead of the next campaign peak.

## Easily confused situations
High traffic does not mean capacity is the cause: if workers have free slots, or one version fails much more than another, look elsewhere. Combine traffic data with worker saturation and queue growth before deciding.

## Metrics to request
Request rate vs baseline; traffic by region and tenant; queue depth; worker utilization.
