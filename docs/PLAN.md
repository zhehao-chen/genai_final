# Project Plan · SRE Incident Triage Copilot

An incident triage assistant for a simulated video-export service. The user enters an alert, recent changes and a log summary; a **TF-IDF + LR classifier trained on my labels** decides whether to check a release, capacity, a dependency or a configuration change first; **BGE + FAISS** finds the relevant runbook passages, with the ranking adjusted by the classifier; with enough evidence an LLM writes cited troubleshooting advice, otherwise the Copilot asks for the one metric that matters most.

**Research question:** compared with asking an LLM directly (A) and with plain BGE RAG (B), does retrieval guided by the trained classifier (C) raise the runbook hit rate and the quality of the advice?

**Division of labor (decided):** TF-IDF + LR decides *what to check first*; BGE + FAISS decides *which runbooks are worth reading*; the two meet only in the ranking (soft weighting), with no feature fusion.

Status: all stages are complete (✅). Each table lists what was built, the course concepts it uses and the files.

---

## 0. Software

| Software / library | Use | Course |
|---|---|---|
| Python 3.12 + venv (`.venv/`) | project environment (Python 3.15 has no stable PyTorch wheel yet) | L4a reproducible engineering |
| pandas / JSONL | storing and checking incident data | L1, L4b |
| scikit-learn | TF-IDF, Logistic Regression, Macro F1, confusion matrices | L1, L2, L4b |
| Ollama + `bge-base-en-v1.5` | text embeddings (the same model as HW5) | L3, L5 |
| PyTorch | comparison model BGE + MLP (logits, cross-entropy, backpropagation, Adam) | L2 |
| FAISS (`IndexFlatIP`) | runbook vector search (chunking and index from HW5 `rag_optimized.py`) | L5 |
| LangGraph | classify → retrieve → evidence check → advice / follow-up (conditional edges, as in HW7 `7-2.py`) | L6 |
| Streamlit | demo app (status panel as in HW7) | L6 |
| OpenAI / OpenRouter / Ollama `Llama-3.2-1B` | advice generation; switch with `LLM_BACKEND` | L5, L7 |
| SemIf (`semif_server.py`) | decision model: is the evidence enough? (experiments D–F) | L7 |
| Matplotlib | training curves, confusion matrices | L2, L4b |
| Git / GitHub (`zhehao-chen/genai_final`) | version control | L4a |

> **Language:** incident descriptions and runbooks are in English (`bge-base-en-v1.5` and the TF-IDF vocabulary are English); app inputs must be in English too.

---

## Stage 1 · Scenario ✅

| Deliverable | How | Concepts | Files |
|---|---|---|---|
| Five labels | deployment / capacity / dependency / configuration / insufficient_evidence | L4b label quality | [triage/config.py](../triage/config.py) |
| Labeling rule | `derive_label()` labels from the **signals visible in the current snapshot** only (early snapshot with only the failure rate → insufficient) | L4b labels match the visible information | [triage/data_gen.py](../triage/data_gen.py) |
| Runbook library | 13 runbooks: 4 directions × 3 + `GEN-01`; each has When to use / Verification steps / Easily confused situations / Metrics to request | L5 | [runbooks/](../runbooks/) |

## Stage 2 · Data ✅

| Deliverable | How | Concepts | Files |
|---|---|---|---|
| Simulated incidents | 32 scenario families × 4 incidents × 3 snapshots = **384 snapshots**; several phrasings per signal with random numbers; information accumulates | L1, L2 | [data/incidents.jsonl](../data/incidents.jsonl) |
| Confusing cases | a release just before the failure while capacity, a dependency or configuration is the cause; a growing queue with idle workers; a release and a config push together; unrelated deploys added to 35% of non-deployment incidents | L4b data limitations | same |
| Grouped split | grouped by scenario family: 7 families per direction → 5/1/1; 4 insufficient-only families → 2/1/1; 264 / 60 / 60 snapshots | L2, L4b | [triage/split.py](../triage/split.py) |
| Handwritten test set | 24 free-form cases, reported separately | L4b out-of-distribution evaluation | [data/handwritten_test.jsonl](../data/handwritten_test.jsonl) |

## Stage 3 · Training and model selection ✅

| Step | How | Concepts | Files |
|---|---|---|---|
| Triage model (default) | TF-IDF (1–2-grams, 2,065 features) + Logistic Regression (C = 100, class_weight = balanced) | L1 | [triage/train_baseline.py](../triage/train_baseline.py) |
| Comparison model | frozen BGE → Dropout → Dense(64) → ReLU → Dense(5), 49,541 parameters; Adam, lr 1e-3, batch 16, 40 epochs, class-weighted cross-entropy; best epoch by validation Macro F1 | L2, L3/L5 | [triage/train_mlp.py](../triage/train_mlp.py) |
| Model selection | 6-fold grouped cross-validation (train+val) chooses the model, C and the threshold; the test split is used only at the end | L2 | [triage/cross_validate.py](../triage/cross_validate.py) |
| Evaluation | Macro F1, per-class recall, confusion matrices, insufficient→definite rate, advise-or-ask decisions | L4b, L7 | [triage/evaluate_classifiers.py](../triage/evaluate_classifiers.py) |
| Fusion ablation | TF-IDF / BGE / concatenation / probability averaging, plus a BGE cosine diagnostic | L3, L5 | [triage/representation_analysis.py](../triage/representation_analysis.py) |

| Model | Grouped CV Macro F1 | Test | Handwritten |
|---|---|---|---|
| **TF-IDF + LR (default)** | **0.82 ± 0.11** | **0.73** | **0.87** |
| BGE + MLP | 0.66 ± 0.13 | 0.62 | 0.70 |

**Findings:**
1. **On small data the simpler model fits better.** BGE + LR also reaches only 0.73 (CV), so the bottleneck is the representation, not the classifier head. BGE puts "the new version fails more" and "both versions fail equally" at cosine 0.990; concatenation and probability averaging gave no reliable gain (best +0.01, 3 folds won and 3 lost).
2. **Shortcut learning was observed.** In the first data version, almost every training family that mentioned a deploy was labeled deployment; the MLP reached Macro F1 0.30 on test, and 33 of its 34 errors were deployment predictions. I then added "a release happened, but look elsewhere" training families, unrelated deploys and full signal coverage. (Scores of different data versions are not directly comparable.)
3. **A single validation split is unreliable** (first version: MLP val 0.62 / test 0.30), so model selection moved to grouped cross-validation.
4. **Abstention threshold:** the threshold chosen by Macro F1 is 0; a 0.5 gate before advice was also tested and dropped (Stage 5).
5. **Remaining weaknesses:** config recall 1/8 for the test family "release and config push at the same time"; free wording such as "both the old and the new version are affected" is pulled towards deployment by "release / new version".

> **Note:** the error analysis of the first version's test and handwritten sets led me to change the data generator, so those two numbers are somewhat optimistic. For that reason, Stage 5 adds a one-time final test on 20 new cases (report section 8.5).

---

## Stage 4 · Integration ✅

```
Streamlit → TF-IDF + LR (direction) → BGE + FAISS over the whole library → ranking adjusted by the classifier's scores
          → enough evidence? ─ yes → LLM writes cited troubleshooting advice
                             └ no  → ask for the one missing metric that matters most
```

| Component | Implementation | Concepts and reuse | Files |
|---|---|---|---|
| Runbook index (offline) | chunked by heading (HW5 `split_markdown`), 52 chunks; BGE vectors in FAISS, each chunk with runbook_id, direction and text; editing a runbook only rebuilds the index | L5; reuses `rag_optimized.py` | [triage/retrieval.py](../triage/retrieval.py) |
| Classifier-guided retrieval | `score = best chunk similarity + α·P(direction of the runbook)`, α = 0.3 (chosen on validation); similarity only when the top score < 0.5; runbooks of other directions stay candidates | L5, L7 | same |
| Evidence check | a definite direction from the classifier → advice; insufficient → ask SemIf, and ask the user only if SemIf agrees (the 0.5 gate was tested and dropped) | L6 conditional edges, L7 decision models | [triage/evidence.py](../triage/evidence.py), [triage/semif.py](../triage/semif.py), [semif_server.py](../semif_server.py) |
| Follow-up question | keyword checks for the signals already present (sentences saying data is not available do not count); context first (a deploy without a version split → ask for the version split), then the metric that would confirm the classifier's most likely direction | L7 decisions | same |
| Advice generation | four fixed sections; only the input and the retrieved runbooks; runbooks are data, not instructions; only the four sections are kept; citations are checked against the retrieved runbooks. The few-shot example is used only with API models (the 1B model copies it) | L5 few-shot, structured output | [triage/advice.py](../triage/advice.py), [triage/llm.py](../triage/llm.py) |
| LangGraph | classify → retrieve → check_evidence → (conditional edge) generate_advice / ask_followup | L6 | [triage/graph.py](../triage/graph.py) |
| App | left: alert / changes / logs and examples; right: direction scores, Top-3 runbooks (similarity, boost, score), advice or follow-up question; sidebar switch between B and C | L6 | [app.py](../app.py), [triage/examples.py](../triage/examples.py) |

## Stage 5 · Evaluation ✅

| Experiment | Status | Result |
|---|---|---|
| Retrieval: B vs C, correct runbook in the Top-3 | ✅ | 31 definite test snapshots: **0.81 → 0.94**; 29 insufficient snapshots finding GEN-01: 0.66 → 1.00; 11 snapshots the classifier got wrong: 0.91 → 0.82 (the cost of soft weighting) |
| 0.5 gate before advice | ✅ dropped | out-of-fold: wrong advice 8 → 4 but 19 more questions; in the answer experiment gpt-4.1-mini corrected the classifier's wrong hints, so the gate only added questions (test 8 → 12 of 31) |
| Answer quality A / B / C (gpt-4.1-mini answers, LLM judge without the label) | ✅ | right direction on definite snapshots: 100% for A, B and C (ceiling); expected runbook cited: B 81% → C 94%; commits to a direction on insufficient evidence: A 100%, B 97%, C 90%, the Copilot (C+ask) 0%, at the cost of a question on 26% of definite snapshots |
| One-time final test on 20 new cases | ✅ | written after freezing the system, committed before any model saw them (Slack, pager, status page, on-call notes, summaries); TF-IDF 0.60, MLP 0.63; retrieval B = C = 0.88; the Copilot still never commits on insufficient evidence, but asks on 38% of definite cases. I wrote the cases, so they are not independent |
| D: SemIf evidence check (stratified 20% sample) | ✅ | a five-way question works best on validation (1.00; yes/no only 0.60); unnecessary questions test 43% → 14%, handwritten 25% → 0%, new cases 25% → 25%; still never commits on insufficient evidence; SemIf alone is too cautious (asks on 57–75%). Small samples: indicative only |
| Model routing | not adopted | one API model was enough; the API cost of all experiments stayed at a few dollars |

Files: [triage/evaluate_retrieval.py](../triage/evaluate_retrieval.py), [triage/evaluate_answers.py](../triage/evaluate_answers.py), [triage/evaluate_final.py](../triage/evaluate_final.py), [triage/evaluate_semif.py](../triage/evaluate_semif.py), [reports/](../reports/)

## Stage 6 · Agent loop ✅

```
user input → TF-IDF + LR (first direction) → BGE + FAISS (runbooks) → initial incident state
→ [LLM reads the state → tool call? yes → query metrics / release records → record the results and refresh the runbooks → ask the LLM again]
→ no → SemIf: enough evidence? yes → return cited advice; no → anything left to check? yes → record the metrics to check, continue; no → ask the user / explain the evidence gap
```

| Component | Implementation | Concepts | Files |
|---|---|---|---|
| Simulated telemetry | the generator records each incident's hidden state (data unchanged); 9 metrics plus release records, readings reuse the incident's own sentences and numbers; in the insufficient-evidence scenarios the key data is unavailable | L4b simulated data | [triage/telemetry.py](../triage/telemetry.py) |
| Tools | `query_metric`, `query_release_records`, `search_runbooks` (OpenAI function calling) | L6 agents, tool calling | [triage/agent.py](../triage/agent.py) |
| RAG keeps up with new evidence | after every tool round, retrieval runs again on the description plus the findings, and new runbooks are added to the state | L5 RAG | same |
| Evidence check | SemIf (five-way question) reads the description, the tool results and the unavailable data; the classifier is the fallback when SemIf is offline | L7 decision models | same |
| App | sidebar switch "Agent loop with tools"; 4 examples with simulated telemetry; investigation table | L6 | [app.py](../app.py) |

**Experiment E** (20 test incidents, starting from the first snapshot): decisive cases 0/16 without tools → 11/16 with the agent (5 follow-up questions, 0 wrong); the 4 insufficient incidents: never committed. A first version with the classifier as the evidence judge reached 16/16 but committed on 3 of the 4 insufficient incidents (fooled by "X is normal" findings), so the judge is SemIf. Files: [triage/evaluate_agent.py](../triage/evaluate_agent.py).

## Stage 7 · Cross-incident triage ✅

```
incidents in the same time window → the agent loop per incident (in parallel) → summary of symptoms, timeline and evidence
→ [propose candidate common causes → check shared dependencies, changes and blast radius → SemIf: is one common cause supported?]
   supported → common root cause hypothesis and the evidence per incident; key evidence missing and still checkable → extra checks, then judge again;
   contradicted or still insufficient → independent investigations, unresolved link noted
```

| Component | Implementation | Concepts | Files |
|---|---|---|---|
| Multi-service simulation | three export entry points (mobile, web, enterprise API); shared worker pool, metadata database and publishing API; regional storage buckets; 10 windows (5 common cause, 3 coincidental, 2 inconclusive) | L4b simulated data | [triage/windows.py](../triage/windows.py) |
| Cross-incident tools | dependency map, change calendar, blast radius, health of shared components | L6 tool calling | same |
| Cross-incident flow | LangGraph: agent loop per incident → summary → LLM proposes and checks candidates → SemIf three-way verdict (supported / contradicted / insufficient) → extra checks / output | L6, L7 | [triage/correlation.py](../triage/correlation.py), [triage/semif.py](../triage/semif.py) |
| App | second tab "Multiple incidents" | L6 | [app.py](../app.py) |

**Experiment F:** the Copilot gets 10/10 windows right (common cause with the right component 5/5; coincidental windows kept apart 3/3; inconclusive windows flagged as insufficient 2/2); merging incidents with the same triage direction gets 7/10 (W06 merges two unrelated dependency failures). The first run scored 9/10: W09, with every dashboard down, was merged; the rule "a common cause must name a concrete component" was added afterwards and only W09 was re-run. Files: [triage/evaluate_correlation.py](../triage/evaluate_correlation.py).

## Stage 8 · Delivery ✅

- ✅ Runnable code, data, [report.md](../report.md) (experiments A–F) and a README with screenshots and the design reasoning.
- Demo (`app.py` examples): the same incident at minute 5 (only a deploy) → asks for the version split; minute 8 (both versions equal, workers idle, the classifier leans towards deployment at 0.34) → advice, where gpt-4.1-mini rejects the hint and points to dependencies by elimination; minute 10 (storage timeouts) → dependency at 0.74; plain BGE retrieval would miss DEPN-01 (rank 4), classifier guidance moves it to rank 2, and the advice cites DEPN-01.
- Failure case: the free-text walkthrough is classified as deployment (0.52), and guidance pushes DEPN-01 from rank 3 to rank 4.

---

## Reproduction

```bash
python3.12 -m venv .venv && .venv/bin/pip install -r requirements.txt
ollama pull hf.co/CompendiumLabs/bge-base-en-v1.5-gguf
.venv/bin/python -m triage.data_gen && .venv/bin/python -m triage.split
.venv/bin/python -m triage.cross_validate
.venv/bin/python -m triage.train_baseline && .venv/bin/python -m triage.train_mlp
.venv/bin/python -m triage.evaluate_classifiers
.venv/bin/python -m triage.retrieval && .venv/bin/python -m triage.evaluate_retrieval
.venv/bin/python -m triage.evaluate_answers      # A/B/C, needs OPENAI_API_KEY (results cached)
.venv/bin/python -m triage.evaluate_final        # final test (run once; answers cached)
~/Desktop/SemIf-OpenJev/.venv/bin/python semif_server.py --gpu-layers -1   # SemIf server (second terminal)
.venv/bin/python -m triage.evaluate_semif --fraction 0.2   # experiment D (20% sample)
.venv/bin/python -m triage.evaluate_agent --split val       # experiment E: design check on validation
.venv/bin/python -m triage.evaluate_agent --split test      # experiment E: test (results cached)
.venv/bin/python -m triage.evaluate_correlation             # experiment F: cross-incident triage (results cached)
.venv/bin/streamlit run app.py
```
