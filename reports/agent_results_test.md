# Experiment E: agent loop from the first snapshot (about minute 5), test split

20 test incidents; the right outcome is what a complete investigation of the simulated telemetry establishes (16 with a definite direction, 4 where the key data is unavailable or inconclusive).

| System (same first snapshot) | Decisive: correct direction | Wrong direction | Asked | Insufficient: asked or explained the gap | Insufficient: committed |
|---|---|---|---|---|---|
| Copilot without tools (C+ask) | 0% | 0% | 100% | 100% | 0% |
| Agent loop (tools + evidence check) | **69%** | 0% | 31% | 100% | 0% |

Agent cost per incident: 9.4 tool calls, 2.9 LLM turns, 1.1 SemIf calls, 25 s. Advice on decisive incidents cites an expected runbook in 82% of cases; unsupported citations in 0%.
