# DEPLOY-02 Canary and progressive rollout failures

## When to use
A build is being rolled out progressively (canary pool or a percentage of pods) and failures, crashes or OOMKilled restarts are concentrated on the canary or new-build pods while the stable pool is normal.

## Verification steps
1. Compare the canary pool and the stable pool: failure rate, restarts, memory usage.
2. Check OOMKilled events and memory growth on new-build pods (memory leak or higher memory per job).
3. Pause the progressive rollout; do not increase the percentage while the canary is unhealthy.
4. If the canary is the cause, roll the canary back and confirm the stable pool still serves traffic.

## Easily confused situations
OOMKilled restarts can also come from unusually large input videos (capacity). The question is whether restarts are concentrated on the new build. If canary and stable fail equally, the rollout is not the cause.

## Metrics to request
Canary vs stable failure rate; restarts and memory per build; rollout percentage over time.
