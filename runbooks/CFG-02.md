# CFG-02 Permissions, IAM policy and credential changes

## When to use
Uploads or writes fail with 403 AccessDenied, 401 Unauthorized, or "permission denied", after a bucket policy, IAM role, tenant bucket permission or secret rotation change. Can be global (rotated credentials) or limited to one region or tenant group.

## Verification steps
1. Find recent IAM, bucket policy and secret changes; check which principal the workers use.
2. Verify workers loaded the new credentials (stale secrets after rotation are common).
3. Test a write with the worker's identity against the affected bucket.
4. Revert the policy or redeploy the correct secret; confirm writes succeed.

## Easily confused situations
403/401 errors look like storage failures but storage itself is healthy: this is configuration, not a storage outage (DEPN-01). Check the storage provider's status to rule out an outage.

## Metrics to request
Error codes on storage writes; IAM and secret change log; affected regions and tenants.
