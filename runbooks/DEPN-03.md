# DEPN-03 Third-party publishing API and CDN failures

## When to use
Transcoding succeeds but the publish step fails because the third-party publishing API returns 5xx or times out, or workers cannot download source media from the CDN (download timeouts).

## Verification steps
1. Split failures by pipeline stage: source download, transcode, upload, publish.
2. Check the partner API status page and our error rate per partner endpoint.
3. Check CDN latency and timeout rate for source fetches.
4. Mitigate: queue publish retries with backoff, mark exports as "saved, publish pending", switch CDN origin.

## Easily confused situations
If only one tenant's publish target fails with 401/403, the cause is usually that tenant's credentials or permissions (CFG-02). If transcoding itself fails, look at workers or the release instead.

## Metrics to request
Failure rate per pipeline stage; partner API error codes; CDN fetch latency and timeouts.
