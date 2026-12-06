# CFG-03 Feature flags and regional configuration rollouts

## When to use
A feature flag, routing table or regional configuration was changed, and failures are limited to one region (or the slice that received the change). Old and new worker versions fail equally, so a release is not the cause.

## Verification steps
1. List config pushes and flag changes in the last hour and which regions or tenants received them.
2. Compare affected and unaffected regions: which config values differ?
3. Turn off the flag or revert the config in the affected region; confirm recovery.
4. Add the config to the change review that runs before regional rollouts.

## Easily confused situations
A config push and a code release can happen at the same time: split by version and by region. If versions fail equally and one region is affected after a config push, check the config first. A regional storage outage without any config change is a dependency problem (DEPN-01).

## Metrics to request
Failure rate by region and by version; config and flag change log with target regions.
