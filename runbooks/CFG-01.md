# CFG-01 Quota and rate-limit configuration changes

## When to use
Jobs are rejected with 429 or "quota exceeded", usually for one tenant group or plan tier, after a quota or rate-limit configuration change.

## Verification steps
1. Find recent changes to per-tenant quotas, plan limits and rate limits.
2. Compare affected and unaffected tenants: which quota values differ?
3. Revert the quota change or raise the limit for the affected tenants.
4. Confirm rejections stop and queued exports are retried.

## Easily confused situations
429 responses from the storage provider (throttling) are a dependency problem. A failure limited to one tenant group without any quota or permission error needs more evidence.

## Metrics to request
Error codes by tenant group; recent quota and rate-limit config diffs; request rate per tenant.
