# DEPLOY-03 Export API or client release regression

## When to use
A new export API (or client) version was released and requests through the new version fail validation or are rejected more often than requests through the old version. Workers and storage are healthy.

## Verification steps
1. Split request failures by API version and client version.
2. Look for validation errors, schema changes, renamed parameters or changed default export presets.
3. Replay a failing request against the old API version.
4. Roll back the API release or add a compatibility shim; confirm the failure rate drops.

## Easily confused situations
Rejections with "quota exceeded" are a quota configuration problem (CFG-01), not an API regression. If all API versions fail equally, look further down the pipeline.

## Metrics to request
Failure rate by API version and client version; top error codes per version; API deploy time.
