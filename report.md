# SRE Incident Triage Copilot: Final Project Report

**Status:** complete: data, classifiers, retrieval, the LangGraph + Streamlit app, the A/B/C answer-quality experiment, a one-time final test on 20 fresh cases (section 8.5), experiment D with the SemIf decision model on a 20% sample (section 8.6), an agent loop that investigates simulated telemetry with tools (sections 7.4 and 8.7), and cross-incident triage for several incidents in the same time window (sections 7.5 and 8.8).

**Related files:** [project plan with course concepts and software (docs/PLAN.md)](docs/PLAN.md) · [screenshots of the app (README)](README.md#screenshots), image files in [docs/screenshots/](docs/screenshots/) · [README](README.md) · [GitHub repository](https://github.com/zhehao-chen/genai_final)

## 1. Objective

In the first minutes of an incident, the on-call engineer has to decide where to look first. My project builds a Copilot for a simulated video-export service (export API → job queue → transcode workers → object storage → publish step). From what is visible 5–10 minutes into an incident, it:

1. predicts which direction to investigate first, with a classifier I trained;
2. retrieves the runbooks worth reading with BGE + FAISS, ranked with help from the classifier;
3. writes cited next steps with an LLM, or asks one follow-up question when the evidence is not enough.

**Research question:** compared with asking an LLM directly (A) and with plain BGE RAG (B), does classifier-guided retrieval (C) put the right runbook in front of the LLM more often and lead to better troubleshooting advice?

The trained classifier narrows the search, RAG finds the material, and the LLM explains it. Replacing the LLM would not remove the classifier's contribution.

**Findings in brief** (simulated data; details in section 8):

- **Retrieval:** on the held-out test set, classifier guidance puts the right runbook in the Top-3 for 94% of snapshots with a definite label, against 81% for plain BGE RAG. On 20 fresh, differently worded cases it gives no gain (88% for both), because the classifier itself drops to Macro F1 0.60 there.
- **Direction:** gpt-4.1-mini names the right direction almost always without help (all definite test snapshots; 15 of 16 fresh cases without RAG, 16 of 16 with it), so the classifier adds little to direction accuracy.
- **Restraint:** when the evidence is not enough, systems that always answer commit to a direction 75–100% of the time; the Copilot asks a follow-up question instead (0% on both sets). The cost is a question on 26% (test) and 38% (fresh cases) of the snapshots that did have enough evidence.
- **Decision model (experiment D):** letting the SemIf decision model veto a follow-up question (ask only when the classifier and SemIf both find the evidence insufficient) reduced over-asking on a 20% sample (test: 3 of 7 definite snapshots asked → 1 of 7) without advising on insufficient evidence (0 of 8). SemIf alone is too cautious.
- **Agent loop (experiment E):** starting from the minute-5 snapshot, the LLM queries simulated metrics and release records until SemIf finds the evidence sufficient. It reaches the right direction in 11 of 16 decisive test incidents, where the Copilot without tools always asks at minute 5, and it never commits when the key data is unavailable (0 of 4). A first version that let the classifier judge the evidence reached 16 of 16 but committed in 3 of 4 of those incidents.
- **Cross-incident triage (experiment F):** on 10 simulated windows of two incidents each, the Copilot named the shared component in all 5 windows with a common cause, kept the 3 coincidental windows apart (one pairs two dependency failures of different components) and flagged both inconclusive windows. Merging incidents whose triage direction matches gets 7 of 10. The first run scored 9 of 10; the fix (a common cause must name a concrete component) was added after seeing the error.

**How the project grew.** I built the project in four stages; each stage starts from what the previous one could not do.

1. **Train and compare triage models, keep the better one.** I first built the simulated data and trained two classifiers, TF-IDF + Logistic Regression and frozen BGE embeddings with a small PyTorch network, compared them with grouped cross-validation, and kept TF-IDF + LR (sections 3–6). Together with classifier-guided RAG and the LLM answer, this is the core of the Copilot (sections 7.1–7.3), evaluated in sections 8.1–8.5, including experiments A–C.
2. **Add the SemIf decision model.** The classifier alone often asked a follow-up question although the evidence was there, especially on new wording. The SemIf decision model now gives a second opinion before the Copilot asks (section 8.6, experiment D).
3. **Add an agent loop with the LLM.** With the core in place, I brought the Copilot closer to how incidents are really handled: an on-call engineer does not wait for someone to paste more metrics, they open the dashboards and release records. In the agent loop the LLM calls tools to collect that evidence itself, and SemIf decides when it is enough (sections 7.4 and 8.7, experiment E).
4. **Add cross-incident triage.** Alerts rarely come alone: several services often fail in the same time window, and the first question is whether they share one cause. Cross-incident triage answers it and completes the common alert-triage workflow (sections 7.5 and 8.8, experiment F).

## 2. System overview

```mermaid
flowchart LR
    A["Incident description<br/>alert, recent changes, logs"] --> B["TF-IDF + LR<br/>triage direction"]
    B --> C["BGE + FAISS<br/>search the whole runbook library"]
    C --> D["Re-rank:<br/>similarity + α·P(direction)"]
    D --> E{"Evidence<br/>sufficient?"}
    E -- yes --> F["LLM: cited next steps"]
    E -- no --> G["Ask one follow-up question"]
```

| Component | Implementation | Course concepts |
|---|---|---|
| Triage classifier | TF-IDF (1–2-grams) + Logistic Regression, trained on my labels | L1 features, L2 supervised learning and validation |
| Runbook index | 13 Markdown runbooks, chunked by heading, embedded with the pretrained `bge-base-en-v1.5`, exact FAISS inner-product index (from HW5) | L3/L5 embeddings, vector RAG |
| Guided ranking | the classifier's scores re-rank the retrieved runbooks (soft weight) | L5 RAG, L7 decisions |
| Evidence check | the classifier's verdict, double-checked by the SemIf decision model (local Qwen3.5-4B, `semif_server.py` from HW7) | L7 decision models |
| Workflow | LangGraph with a conditional edge (advice vs follow-up) | L6 |
| Agent loop | the LLM calls tools (metrics, release records, runbook search) over simulated telemetry; SemIf decides when the evidence is enough | L6/L7 agents and decision models |
| Cross-incident triage | one agent loop per incident, then an LLM with cross-incident tools (dependency map, change calendar, blast radius, component health); SemIf judges whether one common cause is supported | L6/L7 |
| Generation | four-section prompt with citations; OpenAI/OpenRouter or local Llama-3.2-1B | L5 few-shot, structured output |
| UI | Streamlit | L6 |

Only the classifier is trained on my labels. BGE is used as is, so adding a runbook only requires rebuilding the index.

## 3. Data

### 3.1 Simulated incidents

A generator (`triage/data_gen.py`) produces 32 scenario families (for example "storage timeout right after a release"), 4 incidents per family and 3 snapshots per incident at about minutes 5, 8 and 10: **384 snapshots**. A snapshot is a set of signals (version split, worker utilization, queue depth, storage latency, config change, region scope, error types, …), each written from 2–5 paraphrases with random numbers. Information accumulates across snapshots, as it does in an incident channel.

### 3.2 Labels follow the visible evidence

One rule function assigns the label from the signals visible in that snapshot, not from the eventual root cause. If the only signal at minute 5 is "the failure rate went up", the snapshot is `insufficient_evidence`, even if the incident later turns out to be a storage outage. Otherwise the model would be asked to guess, from identical early symptoms, a cause that is only known later. Label counts: insufficient_evidence 173, dependency 63, configuration 57, capacity 46, deployment 45.

The families include the confusing cases from my plan: a release right before the failure while both versions fail (so capacity, dependency or configuration is the right direction), a growing queue with idle workers stuck in storage retries, and a release and a config push at the same time. Non-deployment families also carry an unrelated deploy in 35% of incidents (section 5.1 explains why).

### 3.3 Grouped split and handwritten cases

All snapshots of an incident, and all incidents of a family, stay in one split; otherwise near-copies of training rows would inflate test scores. Per direction, 7 families go 5 / 1 / 1 to train / val / test, and the insufficient-only families go 2 / 1 / 1: 264 / 60 / 60 snapshots. The held-out test families contain the confusing patterns, including the demo case.

I also wrote 24 free-form cases in a chat-like style (`data/handwritten_test.jsonl`) to check whether the models only learned the templates.

### 3.4 Runbooks

13 short runbooks: three per direction plus GEN-01 ("which signals to collect in the first 10 minutes"). Each has the same sections: When to use, Verification steps, Easily confused situations, Metrics to request.

## 4. Triage classifiers

### 4.1 Two models

| Model | Input | Trained part |
|---|---|---|
| Baseline | TF-IDF of the description (2,065 features) | Logistic Regression, class-balanced |
| Neural (planned main model) | frozen BGE embedding (768-d) | Dropout → Dense(64) → ReLU → Dense(5), 49,541 parameters; Adam, lr 1e-3, batch 16, 40 epochs, class-weighted cross-entropy on the logits; the epoch with the best validation Macro F1 is kept |

The neural model uses the L2 training loop: logits → cross-entropy → backpropagation → Adam update, with softmax only to display scores.

### 4.2 Model selection with grouped cross-validation

With one held-out family per class, a single validation split is too noisy (section 5.2). I chose the model, the regularization strength C and the abstention threshold with **6-fold grouped cross-validation** on train+val, where fold k holds out the k-th family of every direction. The test split was used once at the end.

| Model | Grouped CV Macro F1 (train+val) | Test Macro F1 | Handwritten Macro F1 |
|---|---|---|---|
| **TF-IDF + LR (C = 100)** | **0.82 ± 0.11** | **0.73** | **0.87** |
| BGE + MLP | 0.66 ± 0.13 | 0.62 | 0.70 |

TF-IDF + LR won the cross-validation and became the triage model. On test it finds every capacity (7/7) and dependency (8/8) snapshot and never pushes an insufficient snapshot to a definite direction (0/29). It misses half of the deployment snapshots (4/8, predicted insufficient) and most configuration ones (1/8): the held-out family "release and config push at the same time, one region affected" is its weakest pattern. The neural model reaches a training loss of 0.23 while its validation loss stays at 0.51, so it overfits the 264 training rows.

![Test confusion matrices](reports/figures/confusion_test.png)

![BGE + MLP training curves](reports/figures/mlp_training_curves.png)

## 5. What went wrong on the way

### 5.1 Shortcut learning

In the first version of the data, almost every training family that mentioned a deploy ended in `deployment_regression`; all the counter-examples were in test families. The neural model learned "a deploy is mentioned → deployment": its test Macro F1 was 0.30, and 33 of its 34 test errors were predictions of deployment. I then added training families where a release happened but another direction is right, added unrelated deploys to non-deployment families, and made sure every decisive signal appears in at least one training family. (Scores from different data versions are not directly comparable.)

### 5.2 One held-out family per class is not enough

On that first version, validation and test ranked the models in opposite order (neural: val 0.62, test 0.30; TF-IDF: val 0.49, test 0.75). This is why model selection moved to grouped cross-validation.

### 5.3 Abstention threshold

The threshold that maximizes out-of-fold Macro F1 is 0 for both models: an extra "too unsure" rule does not improve classification, because the `insufficient_evidence` class already does most of the "ask first" work. Section 8.2 tests an extra confidence gate for the app's advise-or-ask decision.

## 6. Why TF-IDF for triage and BGE only for retrieval

- **The representation is the bottleneck, not the classifier head.** A linear classifier on BGE features reaches 0.73 in cross-validation, clearly below TF-IDF; the MLP is lower still.
- **BGE barely separates the decisive contrasts.** With the same alert and deploy sentence, "the new version fails at 30%, the old one at 1%" and "both versions fail at similar rates" have cosine similarity **0.990**, higher than a paraphrase of the first one (0.935). Across train+val, snapshots with the same label average 0.795 and snapshots with different labels 0.784. BGE encodes what a text is about; triage depends on comparisons and negations inside it, which TF-IDF bigrams such as "similar rates" or "look healthy" capture directly.
- **Fusion does not help.** Concatenating TF-IDF and standardized BGE features into one LR, or averaging the two models' probabilities, gave no reliable gain:

| Variant (6-fold grouped CV) | Macro F1 | Folds better / worse than TF-IDF |
|---|---|---|
| TF-IDF + LR | 0.821 ± 0.111 | n/a |
| BGE + LR (best C) | 0.725 ± 0.120 | 0 / 6 |
| Concatenation → LR, both blocks of equal norm | 0.799 ± 0.118 | 2 / 4 |
| Concatenation → LR, best of 12 settings | 0.830 ± 0.099 | 3 / 3 |
| 0.9 × TF-IDF + 0.1 × MLP probabilities | 0.823 ± 0.106 | 2 / 2 |

The more weight the BGE block gets, the lower the score. (On the fresh cases of section 8.5 the gap closes: 0.60 for TF-IDF vs 0.63 for BGE + MLP, one case apart.) Each representation therefore does the job it suits: TF-IDF + LR for triage, and BGE for matching descriptions to runbook passages, where topical similarity is exactly what is needed.

## 7. Copilot integration

### 7.1 Classifier-guided retrieval

The runbooks are split by heading into 52 chunks and embedded once; each chunk keeps its runbook id, direction and text. At query time BGE + FAISS score every chunk against the raw description, so details such as "both versions fail" or "workers are idle" take part in the match. A runbook's similarity is the cosine of its best chunk, and the classifier adds a soft weight:

`score(runbook) = similarity + α · P(direction of the runbook)`

with α = 0.3 chosen on validation (validation hit@3 rose from 0.58 to 0.69), applied only when the top classifier score is at least 0.5. Runbooks of other directions stay candidates, so one classification error does not remove the right runbook. α = 0 is plain RAG (system B).

### 7.2 Evidence check and follow-up

Advice is generated whenever the classifier names a definite direction; when it predicts `insufficient_evidence`, the Copilot asks one question instead. (An extra 0.5 confidence gate was tested and dropped, section 8.2.) The question comes from keyword checks on the description, in which sentences such as "worker dashboards are still loading" do not count as evidence. Context decides first: a deploy without a version split → ask for the failure rate of the new and the old build; a backlog without worker data → ask about worker utilization; a config change without scope → ask about region or tenant. Otherwise the Copilot asks for the signal that would confirm the classifier's most likely direction.

When the SemIf server is running (experiment D), a verdict of "insufficient" is double-checked before the Copilot asks. SemIf answers a closed question with option probabilities and generates no text: which direction is best supported by the facts stated, or "not enough evidence yet". The Copilot asks only if SemIf also picks "not enough evidence yet"; otherwise it advises. Without the server, the classifier decides alone.

### 7.3 Advice generation

The prompt asks for four sections (priority direction, evidence and citations, next verification steps, missing information), using only the description and the retrieved runbooks, which are marked as data rather than instructions. The answer is post-processed to keep only these sections, and citations of runbooks that were not retrieved are flagged in the UI. A few-shot example is included for API models. The local Llama-3.2-1B copied the example's facts and citations instead of following its format in 3 of 4 runs, so the example is left out for that model.

### 7.4 Agent loop

The agent loop puts an investigation between triage and the answer. TF-IDF + LR and BGE + FAISS still run first, and their output (direction scores and the Top-3 runbooks) becomes the initial incident state that the LLM reads.

```mermaid
flowchart TD
    A[Incident description] --> B[TF-IDF + LR: first direction]
    B --> C[BGE + FAISS: runbooks]
    C --> D[Initial incident state]
    D --> E[LLM reads the state]
    E --> F{Tool call?}
    F -- yes --> G[Query metrics or release records]
    G --> H[Record results in the state<br/>and refresh the runbooks]
    H --> E
    F -- no --> I{SemIf: enough evidence?}
    I -- enough --> J[Return cited advice]
    I -- not enough --> K{Anything left to check?}
    K -- yes --> L[Record the metrics to check] --> E
    K -- no --> M[Ask the user / explain the gap]
```

- **Tools.** `query_metric` reads one of nine dashboards (failure rate by version, worker utilization, queue, object storage, metadata DB, CDN, publish API, failure by region and tenant, error types), `query_release_records` lists deploys and config changes, and `search_runbooks` runs BGE + FAISS on a query.
- **Simulated telemetry.** The tools read each simulated incident's hidden state, recorded by the generator without changing the data. Readings reuse the incident's own sentences and numbers; facts the incident never mentions are filled in consistently with its scenario. In the insufficient-evidence scenarios the decisive data is unavailable (for example the per-version dashboard), so a complete investigation cannot settle the direction. Free-text incidents have no telemetry connected.
- **Runbooks keep up with the evidence.** After every tool round, BGE + FAISS search again with the description plus the findings, and new runbooks are added to the state. Without this, the agent diagnosed a storage failure but never saw the storage runbook.
- **Evidence check.** SemIf (five-way prompt) reads the description plus the findings, including which data was unavailable. The classifier is only the fallback when SemIf is offline, because on tool findings it is fooled by sentences such as "metadata database latency is normal", which mention dependencies. If the evidence is not enough and some relevant data has not been checked, the loop tells the LLM what to check and continues; otherwise it asks the user and lists what was checked and what was unavailable. The LLM gets at most 6 turns with tools.

### 7.5 Cross-incident triage

When several incidents start in the same time window, the Copilot investigates them together.

```mermaid
flowchart TD
    A[Incidents in the same time window] --> B[Run the agent loop for each incident]
    B --> C[Summarize symptoms, timeline and evidence]
    C --> D[Propose candidate common root causes]
    D --> E[Check shared dependencies, changes and blast radius]
    E --> F{SemIf: does the evidence support a common cause?}
    F -- key evidence missing, still checkable --> E
    F -- supported --> G[Common root cause and evidence per incident]
    F -- contradicted or still insufficient --> H[Keep independent investigations,<br/>note the unresolved link]
```

- **A platform with shared infrastructure.** Three export entry points (mobile app, web editor, enterprise API) share some components: mobile and web use the same worker pool, metadata database and publishing API; the enterprise API has its own pool and database; every service writes to the object storage bucket of its region.
- **Simulated windows.** I built 10 windows of two incidents that start a few minutes apart, from the same scenario families as before. In 5 the incidents share the failing component (one regional bucket, one database, one config push, one worker release on the shared pool, one saturated pool). In 3 the causes differ; two of these pair incidents with the same triage direction but different components. In 2 the evidence cannot settle it (dashboards down; a shared deploy whose per-version data is unavailable).
- **Steps.** The agent loop runs once per incident, in parallel. Their symptoms, timelines and findings are summarized for an LLM, which proposes candidate common causes and checks them with four tools: dependency map, change calendar, blast radius and component health. SemIf then answers a three-way question: supported, contradicted, or insufficient. When evidence is insufficient, the checks not done yet run automatically (at most twice). A supported cause becomes a report with the shared component, the evidence for each incident and what to verify next. Otherwise every incident keeps its own investigation and the report notes why the link is unresolved.
- **Guard.** A "supported" verdict must name a concrete shared component or change; otherwise it counts as insufficient. I added this after the first run (section 8.8).
- **App.** A second tab, "Multiple incidents", runs a chosen window and shows each incident's own result, the cross-incident checks, the verdicts and the outcome.

### 7.6 Streamlit app

`app.py` has two tabs. In the single-incident tab, the inputs are on the left (alert, recent changes, logs and metrics, preset examples) and the results on the right: direction scores, the Top-3 runbooks with similarity, boost and score, then the advice or the follow-up question; with the agent loop switched on, an investigation table lists every tool call and reading. Sidebar switches toggle between B and C, the SemIf evidence check and the agent loop, and a status panel shows each LangGraph step as it runs. The second tab runs a simulated time window through cross-incident triage. Screenshots of both tabs, with captions: [README, Screenshots](README.md#screenshots); image files: [docs/screenshots/](docs/screenshots/).

## 8. Results

### 8.1 Retrieval: B vs C

Same BGE model, index and query; only the ranking changes. Hit@3 means an expected runbook is in the Top-3.

| Test subset | n | B hit@3 | C hit@3 | B MRR | C MRR |
|---|---|---|---|---|---|
| Definite label | 31 | 0.81 | **0.94** | 0.62 | 0.72 |
| Insufficient (expects GEN-01) | 29 | 0.66 | **1.00** | 0.52 | 1.00 |
| Definite, but the classifier is wrong | 11 | 0.91 | 0.82 | 0.61 | 0.42 |

On the handwritten cases C also helps (definite snapshots: 0.94 → 1.00, n = 18). The last row is the cost of guidance: when the classifier is wrong, the right runbook stays in the Top-3 in 9 of 11 cases, but its rank drops. The sets are small: the 0.13 gain on definite test snapshots is 4 snapshots.

### 8.2 Should low-confidence directions also trigger a question?

I tested a gate that also asks when the top classifier score is below 0.5. On the classifier's out-of-fold predictions it is a trade:

| Out-of-fold, 324 snapshots | Correct advice | Wrong advice | Asked although the evidence was enough | Advice on insufficient evidence |
|---|---|---|---|---|
| No gate | 139 | 8 | 33 | 9 |
| Gate 0.5 | 124 | 4 | 52 | 7 |

It halves the wrong directions at the cost of 19 extra questions: a tie if a wrong recommendation costs twice what a correct one is worth. The answer experiment (section 8.4) settled it. gpt-4.1-mini corrected the classifier's wrong hints (system C chose the right direction in all 31 definite test snapshots), so the gate prevented no wrong advice and only added questions (test: 8 → 12 of 31 definite snapshots; handwritten: 3 → 8 of 18). The deployed Copilot therefore asks only when the classifier predicts `insufficient_evidence`. With a weaker generator that follows the hint, such as the local 1B model, the gate would be worth testing again.

### 8.3 Demo walkthrough and a failure case

The demo follows one incident:

| Snapshot | Classifier | Copilot |
|---|---|---|
| Minute 5: failure rate up, a worker deploy 7 minutes earlier | insufficient (0.96) | asks for the failure rate of the new and the old build |
| Minute 8: + both versions fail equally, workers idle | deployment 0.34 | advice: the LLM rejects the deployment hint and points to dependencies by elimination, without a dependency runbook in the Top-3 (by my labeling rule this snapshot is still insufficient; the tested 0.5 gate would have asked for dependency metrics here) |
| Minute 10: + object storage uploads time out | dependency (0.74) | advice citing DEPN-01: storage latency by region and bucket, the provider's status page, jobs stuck in upload retries |

At minute 10, plain BGE retrieval ranks DEPN-01 fourth, behind DEPLOY-01, CAP-01 and DEPN-03; with guidance it is second and the LLM cites it.

**Failure case.** A free-text version of the same story ("the failure rate went up after the new release; both the old and the new version are affected, the workers still have idle capacity, and object storage requests keep timing out") is classified as deployment (0.52). TF-IDF has not seen this wording, and "release" and "new version" pull it towards deployment. Guidance then moves DEPN-01 from third to fourth place, so the storage runbook no longer reaches the LLM. This is the main weakness of a lexical classifier.

### 8.4 Answer quality: A vs B vs C

All systems use gpt-4.1-mini with the same prompt template; C additionally gets the classifier's top two directions. C+ask is the deployed Copilot: C, but it asks its follow-up question when the classifier predicts `insufficient_evidence`. A judge (gpt-4.1-mini, temperature 0) reads each answer without the label and names the direction the answer tells the engineer to check first, from a closed list or "none"; a follow-up question always counts as "none". It also scores actionability, grounding and the specificity of the missing-information request on a 1–5 scale. The answers and grades are cached in `reports/answers.jsonl`.

| Test: 31 definite + 29 insufficient snapshots | A: LLM only | B: plain RAG | C: guided RAG | C+ask (deployed) |
|---|---|---|---|---|
| Definite: correct direction | 100% | 100% | 100% | 74% (26% asked) |
| Definite: wrong direction | 0% | 0% | 0% | 0% |
| Definite: cites an expected runbook | n/a | 81% | 94% | 91% |
| Insufficient: commits to a direction | 100% | 97% | 90% | **0%** |
| Insufficient: specificity of the missing-information request (1–5) | 4.5 | 5.0 | 5.0 | 3.1 |

On the handwritten cases (18 definite + 6 insufficient), A picks the right direction in 17 of 18, B and C in all 18; C cites an expected runbook in every definite case (B: 94%). On the 6 insufficient cases A and B always commit to a direction, C in 4 and C+ask in none.

- **Direction accuracy saturates.** The simulated descriptions state the decisive facts explicitly, and gpt-4.1-mini reads them correctly even without RAG, so the classifier adds nothing to direction accuracy here. Real incident descriptions are noisier.
- **Guidance improves grounding.** The answer cites the right runbook more often with guidance (81% → 94%), in line with the retrieval results.
- **The clearest effect is restraint.** Every system that always answers commits to a direction on most snapshots without enough evidence; the Copilot asks instead. It also asks on 8 of 31 definite test snapshots, the deployment and configuration cases that the classifier missed.
- **The follow-up questions are generic.** The judge rates them 3.1/5 for specificity, against 4.5–5.0 for the missing-information lists the LLM writes.
- **Actionability and grounding scores saturate** (4.8–5.0 for every system). The judge is the same model as the generator and lenient, so these two scores cannot separate the systems.

### 8.5 Final test on fresh cases

After freezing the system I wrote 20 new cases (4 per label) in formats the generator does not produce: Slack threads, pager alerts, status-page notes, on-call notes and summaries. They include the confusing patterns, for example a release while both versions fail, or a flag flip alongside a release that really is the cause. I committed them before any model saw them (`data/final_test.jsonl`, commit 3e8f840) and scored them once with `triage/evaluate_final.py`. Only 46% of their 1–2-grams occur in the TF-IDF vocabulary (template test set: 88%, handwritten cases: 48%). The cases are unseen but not independent, because I also wrote the generator.

| | Held-out test set (60) | Fresh cases (20) |
|---|---|---|
| TF-IDF + LR Macro F1 | 0.73 | 0.60 |
| BGE + MLP Macro F1 | 0.62 | 0.63 |
| Retrieval hit@3 on definite snapshots, B → C | 0.81 → 0.94 | 0.88 → 0.88 |
| Answers, definite: correct direction (A / B / C) | 100 / 100 / 100% | 94 / 100 / 100% |
| Answers, insufficient: commits to a direction (A / B / C / Copilot) | 100 / 97 / 90 / 0% | 100 / 75 / 75 / 0% |
| Copilot asks although the evidence was enough | 26% | 38% |

- **The lexical classifier does not transfer well to new wording.** TF-IDF + LR falls to 0.60. Its errors are mostly conservative: 6 of its 8 errors predict `insufficient_evidence`, so the Copilot asks instead of advising, and it never pushes an insufficient case to a direction. BGE + MLP is slightly better (0.63) but calls 2 of the 4 insufficient cases definite.
- **Guided retrieval stops helping when the classifier is wrong this often.** Half of the definite cases are misclassified; hit@3 is unchanged and the mean reciprocal rank drops from 0.81 to 0.74.
- **The restraint effect holds** (0% vs 75–100%), but over-asking grows to 38% of the definite cases.
- **20 cases are few:** one case moves accuracy by 5 points and a class recall by 25 points.

### 8.6 Experiment D: SemIf as a second opinion before asking

SemIf runs locally (Qwen3.5-4B, served by `semif_server.py` from HW7 with all layers on the M2 GPU: about 4–5 s per decision, against 16–35 s on the CPU). To keep the run short, I used a stratified 20% sample of every set (seed 42): 12 validation rows to choose how to ask, then 13 test, 5 handwritten and 5 fresh cases. These samples are small, so the results are indicative only.

**How to ask matters.** On the validation rows, a yes/no question ("do the observations single out one direction?") made SemIf answer "no" almost always (balanced accuracy 0.60). Asking it to choose among the four concrete directions or "not enough evidence yet" worked best (1.00); an extractive "is one of these facts stated?" question came second (0.93).

| 20% sample | Definite + insufficient | Definite, asked: C+ask → D | Insufficient, advised: C+ask → D | SemIf alone: definite asked |
|---|---|---|---|---|
| Test | 7 + 6 | 43% → 14% | 0% → 0% | 57% |
| Handwritten | 4 + 1 | 25% → 0% | 0% → 0% | 75% |
| Fresh cases | 4 + 1 | 25% → 25% | 0% → 0% | 75% |

- **SemIf alone is too cautious:** it asks on most definite cases, so it cannot replace the classifier.
- **As a veto on asking it helps:** it recovers cases the classifier wrongly called insufficient, so over-asking falls on test and handwritten cases and stays the same on the fresh cases, with no advice given on insufficient evidence in the sample. As a judge of "enough evidence vs not", classifier and SemIf combined reach a balanced accuracy of 0.93 / 1.00 / 0.88 (test / handwritten / fresh), against 0.79 / 0.88 / 0.88 for the classifier alone.
- **Cost:** one SemIf call, only when the classifier says the evidence is insufficient.

### 8.7 Experiment E: the agent loop from the first snapshot

Each of the 20 test incidents starts from its first snapshot (minute 3–5), where the Copilot without tools always asks. The right outcome is what a complete investigation of the telemetry can establish: a direction for 16 incidents, and "ask or explain the gap" for the 4 incidents whose per-version data is unavailable. The judge names the direction of each answer without seeing the label. I checked the final design on the 20 validation incidents first: 16 of 16 right, and 4 of 4 asked.

| Test, first snapshot | Decisive (16): right direction | Asked | Wrong | Insufficient (4): committed to a direction |
|---|---|---|---|---|
| Copilot without tools | 0 | 16 | 0 | 0 |
| Agent, classifier judges the evidence (first version) | **16** | 0 | 0 | 3 |
| Agent, SemIf judges the evidence (final design) | 11 | 5 | 0 | **0** |

- **Investigating turns questions into answers.** With tools, the agent goes from a bare alert to the right direction in most incidents and never picks a wrong one.
- **The evidence judge decides the trade-off.** The classifier let every decisive incident through, but also 3 of the 4 incidents whose key data was missing, because it reads "X is normal" findings as dependency evidence. SemIf never let an insufficient incident through, but stopped 5 decisive ones. All 5 come from the confusing scenarios in which a release coincides with another possible cause, and SemIf scored 4 of them between 0.37 and 0.43, just under its 0.5 threshold. The validation incidents gave no reason to move the threshold, so I kept it.
- **Cost:** about 9 tool calls, 3 LLM turns, 1 SemIf call and 25 s per incident. The LLM tends to query almost every dashboard in its first turn rather than only the ones that would change its decision. The advice cites an expected runbook in 9 of the 11 advised test incidents (validation: 8 of 16; the agent often cites the general runbook of the right direction instead of the scenario's specific one) and never cites a runbook it has not seen.
- **Caveat:** the telemetry is simulated, complete and consistent with the incident. Real dashboards are noisier, slower and sometimes contradictory.

### 8.8 Experiment F: cross-incident triage

Each of the 10 windows ran once through the cross-incident graph, which takes about 80 s per window. The baseline merges two incidents when their own investigations name the same direction.

| Windows | Copilot | Same-direction baseline |
|---|---|---|
| Common cause (5) | 5 with the right shared component | 3 merged (no component named) |
| Coincidental (3) | 3 kept apart | 2 kept apart |
| Inconclusive (2) | 2 kept apart, both flagged as insufficient evidence | 2 kept apart |
| **Total** | **10 / 10** (first run 9 / 10) | 7 / 10 |

- **Cross-incident checks settle what single incidents cannot.** In W02 both per-incident investigations ended with a follow-up question, but the health check of the shared database showed connection errors in both services. In W05 one incident was unsettled until the shared pool showed saturation.
- **The same direction is not the same cause.** In W06 both incidents are dependency failures, one in the eu-west-1 storage bucket and one in the enterprise database. The baseline merged them; the Copilot found that they share no failing component.
- **One error, then a guard.** In the first run, W09 (all dashboards down, every health check unavailable) was merged: the LLM proposed "every shared component failed at once" without naming one, and SemIf accepted it (0.77). After adding the concrete-component guard, I re-ran only W09, which was then kept apart as insufficient. The 10 / 10 therefore includes one fix made after seeing the test result.
- **Caveat:** I designed the windows myself, they are few, and their signals are clean. Real windows have more incidents, partial overlaps and noisy timing.

## 9. Responsible AI and limitations

- **Simulated data.** All incidents come from my generator, and the handwritten cases were written by the project author (with AI assistance) rather than by an independent person, so they share vocabulary with the templates. The results apply only to this synthetic setting.
- **Test reuse.** I analysed the errors of an earlier data version on the test and handwritten sets before fixing the generator, so those two numbers are optimistic; the fresh cases confirm this (Macro F1 0.60 against 0.73 and 0.87). The fresh set was scored once, but I wrote it, so a set written by someone else would still be a stronger test.
- **Small held-out sets.** 60 test snapshots from 5 families: one snapshot moves a hit rate by about 3 points.
- **Wording sensitivity.** The classifier is lexical, so new phrasings can flip its decision (section 8.3). Inputs must be in English.
- **LLM as judge.** The judge is the same model as the generator and was not validated against human grades. The direction it extracts is the most reliable measure; its 1–5 scores saturate.
- **Hand-designed windows.** The 10 cross-incident windows were written by me with clear shared or separate causes; they show that the cross-incident loop works, not how often it would be right in production.
- **Simulated telemetry.** The agent's tools read an idealized, internally consistent world; experiment E shows the loop works, not how it would do against real dashboards. Each agent run was done once, and LLM outputs vary between runs.
- **Human in the loop.** The Copilot only suggests checks and shows its evidence: classifier scores, the retrieved runbooks with their scores, unsupported citations, and the signals still missing. A human decides and carries out any change.
- **Failure modes to monitor:** advice on insufficient evidence (deployed Copilot: 0 of 29 test snapshots; systems that always answer: 90–100%) and over-asking (8 of 31 definite test snapshots got a question).

## 10. Reproducibility

Python 3.12, Ollama (`bge-base-en-v1.5`), scikit-learn, PyTorch, FAISS, LangGraph and Streamlit, seed 42; SemIf (Qwen3.5-4B GGUF) via `semif_server.py --gpu-layers -1`, with its decisions cached in `reports/semif_decisions.jsonl`. Agent runs are stored in `reports/agent_traces_*.jsonl` (the first version's in `agent_traces_test_classifier_first.jsonl`), and cross-incident runs in `reports/correlation_traces.jsonl`. README.md lists the commands. Apart from the development history in section 5 and the few-shot observation in section 7.3, every number in this report is produced by a script in `triage/`, with outputs in `reports/`; the generated answers and grades behind section 8.4 are stored in `reports/answers.jsonl`. The code, data generator and runbooks were developed with an AI coding assistant (Claude Code).
