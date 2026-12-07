# SRE Incident Triage Copilot

A course final project. Given what is visible in the first 5-10 minutes of an incident in a simulated video-export service:

1. a **TF-IDF + Logistic Regression** classifier (trained on our labels) decides what to investigate first: release regression, capacity, dependency, configuration, or "not enough evidence yet";
2. **BGE + FAISS** searches the runbook library with the raw description, and the classifier's scores adjust the ranking (soft weighting);
3. an LLM writes cited next steps, or the Copilot asks one follow-up question when the evidence is not enough;
   the SemIf decision model (optional) gives a second opinion before the Copilot asks;
4. optionally, an **agent loop** lets the LLM investigate first: it calls tools (metrics, release records,
   runbook search) over simulated telemetry until SemIf finds the evidence sufficient;
5. for several incidents in the same time window, **cross-incident triage** runs the agent loop per incident and
   then checks shared dependencies, changes, blast radius and component health for one common root cause.

* **[report.md](report.md)**: project report (draft)
* **[docs/PLAN.md](docs/PLAN.md)**: plan, course concepts and software per step, status

## Layout

| Path | Contents |
|---|---|
| `app.py` | Streamlit demo |
| `semif_server.py` | local SemIf decision-model server (from HW7), used by the evidence check |
| `triage/` | data generation, split, training, cross-validation, retrieval, LangGraph workflow, evaluation |
| `data/` | `incidents.jsonl` (384 simulated snapshots), `splits.json`, `handwritten_test.jsonl` |
| `runbooks/` | 13 Markdown runbooks (the RAG knowledge base) |
| `models/` | trained classifiers, runbook FAISS index, chosen settings |
| `reports/` | metrics, error lists and figures |

## Quick start

```bash
python3.12 -m venv .venv && .venv/bin/pip install -r requirements.txt
ollama pull hf.co/CompendiumLabs/bge-base-en-v1.5-gguf
ollama pull hf.co/bartowski/Llama-3.2-1B-Instruct-GGUF      # only for the local LLM backend
.venv/bin/streamlit run app.py
```

Optional, for the SemIf evidence check (needs the `SemIf-OpenJev` checkout with its model; set `SEMIF_ROOT` if it is not in `~/Desktop`):

```bash
~/Desktop/SemIf-OpenJev/.venv/bin/python semif_server.py --gpu-layers -1   # -1 = all layers on the GPU (Metal)
```

The app detects the server and shows its status in the sidebar; without it, the classifier alone decides when to ask.

The trained models and the runbook index are in `models/`. The LLM backend is OpenRouter if `OPENROUTER_API_KEY` is set, else OpenAI if `OPENAI_API_KEY` is set, else the local Ollama model; `LLM_BACKEND=ollama|openai|openrouter` forces one (see `.env.example`). Inputs must be in English.

## Rebuild everything

```bash
.venv/bin/python -m triage.data_gen && .venv/bin/python -m triage.split
.venv/bin/python -m triage.cross_validate           # grouped CV: choose model, C, threshold
.venv/bin/python -m triage.train_baseline && .venv/bin/python -m triage.train_mlp
.venv/bin/python -m triage.evaluate_classifiers     # reports/classifier_results.md
.venv/bin/python -m triage.retrieval                # runbook FAISS index
.venv/bin/python -m triage.evaluate_retrieval       # alpha on validation, B vs C on test
.venv/bin/python -m triage.evaluate_answers         # A/B/C answer quality (API key; answers cached)
.venv/bin/python -m triage.evaluate_final           # one-time final test on data/final_test.jsonl
.venv/bin/python -m triage.evaluate_semif           # experiment D (needs semif_server.py running)
.venv/bin/python -m triage.evaluate_agent --split test  # experiment E: agent loop (API key; SemIf used if running)
.venv/bin/python -m triage.agent                    # run three simulated incidents through the agent loop
.venv/bin/python -m triage.evaluate_correlation     # experiment F: cross-incident triage on 10 windows
.venv/bin/python -m triage.correlation              # run the first three windows with live output
.venv/bin/python -m triage.representation_analysis  # TF-IDF vs BGE ablation
.venv/bin/python -m triage.graph                    # run the demo examples through the workflow
```

All incidents are simulated; results apply only to this synthetic setting. The Copilot only suggests checks: a human decides and carries out any change.
