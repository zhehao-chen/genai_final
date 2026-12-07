# Experiment E: agent loop from the first snapshot (about minute 5)

20 test incidents; the right outcome is what a complete investigation of the simulated telemetry establishes (16 with a definite direction, 4 where the key data is unavailable or inconclusive).

| System (same first snapshot) | Decisive: correct direction | Wrong direction | Asked | Insufficient: asked or explained the gap | Insufficient: committed |
|---|---|---|---|---|---|
| Copilot without tools (C+ask) | 0% | 0% | 100% | 100% | 0% |
| Agent loop (tools + evidence check) | **100%** | 0% | 0% | 25% | 75% |

Agent cost per incident: 9.6 tool calls, 2.5 LLM turns, 0.1 SemIf calls, 9 s. Advice on decisive incidents cites an expected runbook in 94% of cases; unsupported citations in 0%.
