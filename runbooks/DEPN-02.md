# DEPN-02 Metadata database errors

## When to use
Exports fail because job state cannot be read or written: connection errors, "too many connections", slow queries or timeouts on the job metadata database. Workers are often idle while waiting.

## Verification steps
1. Check DB connection count vs pool limit, query latency, lock waits, replication lag.
2. Find the slow or locking queries and the service that sends them.
3. Mitigate: kill runaway queries, increase the pool or connection limit, fail over to a replica.
4. Confirm job state updates succeed and the failure rate drops.

## Easily confused situations
A connection storm can be triggered by a release that opens more connections. Check whether new-version pods open more connections than old ones; if so, treat it as a release regression.

## Metrics to request
DB connections, query latency, error rate, slow query log; connections per service version.
