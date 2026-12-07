# Experiment F: cross-incident triage (10 simulated windows, 2 incidents each)

| Window | Truth | Directions found per incident | Same-direction baseline | Copilot | |
|---|---|---|---|---|---|
| W01 Mobile and web exports fail; storage trouble in eu-west-1 | common: object_storage | dependency, dependency | common | common: object_storage | ✓ |
| W02 Mobile and web exports fail on job-state writes | common: metadata_db | none, none | independent | common: metadata_db | ✓ |
| W03 Web and mobile exports fail in ap-southeast-1 after a flag change | common: config_change | configuration, configuration | common | common: config_change | ✓ |
| W04 Mobile and web exports fail after a worker release | common: worker_release | deployment, deployment | common | common: worker_release | ✓ |
| W05 Mobile and web exports time out during a campaign | common: worker_pool | none, capacity | independent | common: worker_pool | ✓ |
| W06 Mobile exports and enterprise API exports both report dependency errors | independent | dependency, dependency | common | independent (contradicted) | ✓ |
| W07 Web exports and enterprise API exports fail in the same hour | independent | deployment, configuration | independent | independent (contradicted) | ✓ |
| W08 Mobile exports slow down while enterprise exports fail on a canary | independent | none, deployment | independent | independent (contradicted) | ✓ |
| W09 Mobile and web exports fail while dashboards are down | unresolved | none, none | independent | independent (insufficient) | ✓ |
| W10 Mobile and web exports fail after a deploy; per-version data missing | unresolved | none, none | independent | independent (insufficient) | ✓ |

Copilot: 10/10 windows right (common cause with the right component 5/5, independent kept apart 3/3, unresolved kept apart 2/2, of which flagged as insufficient evidence 2/2). Same-direction baseline: 7/10 (common detected 3/5, independent kept apart 2/3, unresolved kept apart 2/2). About 80 s per window.
