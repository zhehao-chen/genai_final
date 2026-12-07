# SRE Incident Triage Copilot

A course final project (Generative AI). An incident Copilot for a simulated video-export platform: from what is visible in the first 5–10 minutes of an incident, a classifier I trained decides what to investigate first, RAG finds the runbooks worth reading, and an LLM writes cited next steps, or asks one follow-up question when the evidence is not enough. On top of that, an agent loop investigates simulated telemetry with tools, and a cross-incident step decides whether several incidents in the same time window share one root cause.

* **Report:** [report.md](report.md): data, models, experiments A–F, results and limitations
* **Plan:** [docs/PLAN.md](docs/PLAN.md): every step with its course concepts and software
* **Screenshots:** [Screenshots section below](#screenshots), with captions; image files in [docs/screenshots/](docs/screenshots/)
* **Repository:** https://github.com/zhehao-chen/genai_final

## How it works

1. **Triage classifier.** TF-IDF + Logistic Regression, trained on my labels, scores five directions: release regression, capacity saturation, dependency failure, configuration issue, or "not enough evidence yet".
2. **RAG.** BGE embeddings + FAISS search 13 Markdown runbooks with the raw description; the classifier's scores re-rank the results (soft weighting).
3. **Evidence check and answer.** If the evidence is sufficient, an LLM (gpt-4.1-mini by default) writes four sections with runbook citations; otherwise the Copilot asks one follow-up question. The SemIf decision model (local Qwen3.5-4B) can veto an unnecessary question.
4. **Agent loop** (optional). The LLM calls tools (dashboard metrics, release records, runbook search) over simulated telemetry, until SemIf finds the evidence sufficient or nothing is left to check.
5. **Cross-incident triage.** For incidents in the same time window: the agent loop per incident, then checks of shared dependencies, the change calendar, blast radius and component health; SemIf decides whether one common root cause is supported.

Everything runs in a LangGraph workflow behind a Streamlit app with two tabs (single incident, multiple incidents).

## Screenshots

**Not enough evidence yet:** a deploy happened, nothing else is known. The classifier says "insufficient evidence", retrieval ranks the general triage runbook first, and the Copilot asks for the failure rate of the new and the old build.

![Follow-up question](docs/screenshots/01_followup_question.png)

**Enough evidence:** both versions fail, workers are idle, object storage times out. The classifier picks "dependency failure", classifier-guided retrieval moves the storage runbook DEPN-01 into the Top-3 (plain BGE ranked it 4th), and the LLM answer cites it.

![Cited advice](docs/screenshots/02_cited_advice.png)

**Agent loop:** starting from the same minute-5 alert, the LLM queries the simulated dashboards, finds that both versions fail equally and that uploads to object storage time out, and SemIf accepts the evidence.

![Agent loop](docs/screenshots/03_agent_loop.png)

**Cross-incident triage:** mobile and web exports fail a few minutes apart. Each incident is investigated on its own; the cross-incident checks show that both write to the degraded eu-west-1 bucket, and SemIf supports one common root cause.

![Cross-incident triage](docs/screenshots/04_cross_incident.png)

## Results at a glance

| Question | Result (details in the report) |
|---|---|
| Which triage model? | TF-IDF + LR: grouped cross-validation Macro F1 0.82 vs 0.66 for frozen BGE + MLP; held-out test 0.73 vs 0.62 |
| Does classifier guidance help RAG? | Correct runbook in the Top-3: 81% → 94% on held-out test snapshots; no gain on 20 fresh, differently worded cases (88% both) |
| Answer quality (gpt-4.1-mini, LLM judge) | Direction right for LLM-only, plain RAG and guided RAG alike (100% on definite test snapshots); expected runbook cited 81% → 94%; on insufficient evidence, systems that always answer commit to a direction 90–100% of the time, the Copilot 0% |
| SemIf as a veto on asking (20% sample) | Unnecessary questions 43% → 14% on test, still no advice on insufficient evidence |
| Agent loop from a minute-5 alert | Right direction in 11 of 16 decisive test incidents (without tools: 0), never a wrong one, and it never committed when key data was unavailable (0 of 4) |
| Cross-incident triage, 10 windows | 10 / 10 (first run 9 / 10); merging incidents with the same triage direction: 7 / 10 |
| Fresh final test (20 new cases) | TF-IDF falls to Macro F1 0.60 on new wording (BGE + MLP 0.63): the main weakness of a lexical classifier |

## Design reasoning and paths not taken

* **Labels follow the visible evidence, not the root cause.** A minute-5 snapshot that only shows "failure rate up" is labeled `insufficient_evidence`, even if the incident later turns out to be a storage outage. *Not taken:* labeling every snapshot with the eventual root cause, which asks the model to guess what is not yet visible.
* **Simulated data, grouped split, grouped cross-validation.** No public incident data matches this task, so a generator writes 384 snapshots from 32 scenario families. All snapshots of a family stay in one split. *Not taken:* a random split (near-copies of training rows would inflate test scores) and model selection on a single validation split (with one family per class, validation and test ranked the models in opposite order).
* **TF-IDF + LR for triage, BGE only for retrieval.** The planned main model was frozen BGE + a PyTorch MLP; it lost (0.66 vs 0.82). BGE puts "the new version fails more" and "both versions fail equally" at cosine 0.990, so it cannot see the contrast triage depends on. *Not taken:* concatenating TF-IDF and BGE features or averaging their probabilities (no reliable gain in a fusion ablation).
* **Counter-examples against shortcut learning.** In the first data version, the MLP learned "a deploy is mentioned ⇒ release regression" (33 of its 34 test errors). I added scenarios where a release happened but another cause is right, and unrelated deploys as noise.
* **Soft re-ranking instead of filtering by class.** The classifier adds α·P(direction) to each runbook's similarity. *Not taken:* keeping only the predicted class's runbooks: one classification error would remove the right runbook; with soft weighting it stays in the Top-3 in 9 of 11 misclassified test cases.
* **When to ask instead of advise.** A 0.5 confidence gate was tested and dropped: gpt-4.1-mini corrected the classifier's wrong hints, so the gate only added questions. SemIf was added as a veto on asking; *not taken:* SemIf as the only judge (too cautious) and a yes/no SemIf question (balanced accuracy 0.60 on validation, against 1.00 for a five-way question).
* **Prompting.** Four fixed sections, runbooks marked as data rather than instructions, and a check that every cited runbook was retrieved. *Not taken:* the few-shot example for the local 1B model, which copied the example's facts in 3 of 4 runs; the 1B model is also not used for any experiment.
* **Agent loop.** RAG is refreshed after every tool round, because the agent otherwise diagnosed a storage failure without ever seeing the storage runbook. *Not taken:* the classifier as the evidence judge: on tool findings such as "metadata database latency is normal" it saw dependency evidence and let 3 of 4 insufficient incidents through.
* **Cross-incident triage.** *Not taken:* "the same triage direction means the same cause" (it merged a storage failure with an unrelated database failure). A common cause must name a concrete shared component; this guard was added after the first run merged a window where every dashboard was down.
* **Considered but not pursued:** LoRA fine-tuning of the embedding model (it would target the BGE weakness above, but needs paired training data and more time), OpenRouter model routing (one API model was enough and the API cost of all experiments stayed at a few dollars), and public post-mortems as extra test data (mapping heterogeneous real systems onto the simulated service would have taken longer than the course allowed).

## Running it

```bash
python3.12 -m venv .venv && .venv/bin/pip install -r requirements.txt
ollama pull hf.co/CompendiumLabs/bge-base-en-v1.5-gguf     # embeddings (required)
export OPENAI_API_KEY=...                                    # or OPENROUTER_API_KEY, see .env.example
.venv/bin/streamlit run app.py
```

* **LLM backend:** OpenRouter if `OPENROUTER_API_KEY` is set, else OpenAI if `OPENAI_API_KEY` is set, else the local Ollama `Llama-3.2-1B-Instruct` (`ollama pull hf.co/bartowski/Llama-3.2-1B-Instruct-GGUF`). `LLM_BACKEND=ollama|openai|openrouter` forces one. The agent loop and cross-incident triage need tool calling, so they are off with the local model.
* **SemIf (optional):** start the decision-model server in a second terminal; the app shows its status in the sidebar and works without it.

  ```bash
  ~/Desktop/SemIf-OpenJev/.venv/bin/python semif_server.py --gpu-layers -1   # -1 = all layers on the GPU (Metal)
  ```
* **Using the app:** in the first tab, load an example and press **Triage**; the "Simulated with telemetry" examples connect the agent loop's tools to a simulated incident. The second tab runs a simulated time window with **Investigate together**. Inputs must be in English.

## What is not in the repository

All data (simulated incidents, test sets, runbooks), trained models, the FAISS index and the cached LLM outputs of every experiment are in the repository; they are small. External:

* the Ollama models above (pulled with `ollama pull`);
* the SemIf decision model: the course's `SemIf-OpenJev` checkout with `models/Qwen_Qwen3.5-4B-Q4_K_M.gguf` (3 GB); set `SEMIF_ROOT` if it is not in `~/Desktop/SemIf-OpenJev`;
* an OpenAI or OpenRouter API key.

## Reproducing the experiments

Cached results make most commands finish in seconds; deleting a cache file re-runs that experiment.

```bash
.venv/bin/python -m triage.data_gen && .venv/bin/python -m triage.split
.venv/bin/python -m triage.cross_validate           # grouped CV: choose model, C, threshold
.venv/bin/python -m triage.train_baseline && .venv/bin/python -m triage.train_mlp
.venv/bin/python -m triage.evaluate_classifiers     # classifier results and figures
.venv/bin/python -m triage.representation_analysis  # TF-IDF vs BGE fusion ablation
.venv/bin/python -m triage.retrieval                # runbook FAISS index
.venv/bin/python -m triage.evaluate_retrieval       # retrieval B vs C
.venv/bin/python -m triage.evaluate_answers         # answer quality A/B/C (API key)
.venv/bin/python -m triage.evaluate_final           # one-time final test on 20 fresh cases
.venv/bin/python -m triage.evaluate_semif --fraction 0.2   # experiment D (SemIf server running)
.venv/bin/python -m triage.evaluate_agent --split test     # experiment E: agent loop
.venv/bin/python -m triage.evaluate_correlation     # experiment F: cross-incident triage
```

## Repository layout

| Path | Contents |
|---|---|
| `app.py` | Streamlit app (single incident and multiple incidents) |
| `semif_server.py` | local SemIf decision-model server (from HW7), with an optional GPU flag |
| `triage/data_gen.py`, `split.py` | incident generator, labeling rule, grouped split |
| `triage/train_baseline.py`, `train_mlp.py`, `cross_validate.py`, `classifier.py` | the two classifiers and model selection |
| `triage/retrieval.py`, `advice.py`, `evidence.py`, `graph.py`, `llm.py` | RAG, prompting, evidence check, LangGraph workflow, LLM backends |
| `triage/semif.py` | SemIf decision questions (evidence check, cross-incident verdict) |
| `triage/telemetry.py`, `agent.py` | simulated telemetry and the agent loop |
| `triage/windows.py`, `correlation.py` | multi-incident windows and cross-incident triage |
| `triage/evaluate_*.py` | experiments; outputs in `reports/` |
| `data/`, `runbooks/`, `models/`, `reports/` | data, knowledge base, trained models and index, results |

All incidents are simulated, so the results apply only to this synthetic setting. The Copilot only suggests checks: a human decides and carries out any change. The code, data generator and runbooks were developed with an AI coding assistant (Claude Code).
