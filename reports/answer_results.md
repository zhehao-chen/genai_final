# Answer quality: A (LLM only) vs B (plain RAG) vs C (classifier-guided RAG)

Generator and judge: `gpt-4.1-mini` (openai). The judge does not see the label.

| Set | System | Definite: correct direction | Wrong direction | No direction | Actionable (1-5) | Grounded (1-5) | Cites an expected runbook | Unsupported citation | Insufficient: commits to a direction | Missing-info specificity (1-5) |
|---|---|---|---|---|---|---|---|---|---|---|
| test (n=31+29) | A | 100% | 0% | 0% | 4.90 | 5.00 | 0% | 0% | 100% | 4.52 |
| test (n=31+29) | B | 100% | 0% | 0% | 4.84 | 5.00 | 81% | 0% | 97% | 5.00 |
| test (n=31+29) | C | 100% | 0% | 0% | 4.90 | 5.00 | 94% | 3% | 90% | 4.97 |
| test (n=31+29) | C+ask | 74% | 0% | 26% | 4.87 | 5.00 | 91% | 4% | 0% | 3.14 |
| test (n=31+29) | C+ask@0.5 | 61% | 0% | 39% | 4.89 | 5.00 | 95% | 5% | 0% | 3.14 |
| handwritten (n=18+6) | A | 94% | 6% | 0% | 4.61 | 5.00 | 0% | 0% | 100% | 4.00 |
| handwritten (n=18+6) | B | 100% | 0% | 0% | 4.94 | 5.00 | 94% | 0% | 100% | 5.00 |
| handwritten (n=18+6) | C | 100% | 0% | 0% | 4.94 | 5.00 | 100% | 0% | 67% | 5.00 |
| handwritten (n=18+6) | C+ask | 83% | 0% | 17% | 4.93 | 5.00 | 100% | 0% | 0% | 2.83 |
| handwritten (n=18+6) | C+ask@0.5 | 56% | 0% | 44% | 4.90 | 5.00 | 100% | 0% | 0% | 2.83 |

* Definite = snapshots whose label is a direction; insufficient = insufficient_evidence snapshots.
* Actionable, grounded and citations are averaged over answers that give advice (C+ask asks a question instead on some snapshots).
* A has no runbooks, so it cannot cite one.
