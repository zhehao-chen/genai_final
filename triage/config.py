"""Shared paths, labels and model names. Every script imports from here so that
training, evaluation and the app always use the same settings."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
CACHE_DIR = DATA_DIR / "cache"
RUNBOOK_DIR = ROOT / "runbooks"
MODEL_DIR = ROOT / "models"
REPORT_DIR = ROOT / "reports"
FIG_DIR = REPORT_DIR / "figures"

INCIDENTS_FILE = DATA_DIR / "incidents.jsonl"
SPLITS_FILE = DATA_DIR / "splits.json"
HANDWRITTEN_FILE = DATA_DIR / "handwritten_test.jsonl"

# Order matters: index i in the classifier's logits is LABELS[i].
LABELS = [
    "deployment_regression",
    "capacity_saturation",
    "dependency_failure",
    "configuration_issue",
    "insufficient_evidence",
]
LABEL_TO_ID = {label: i for i, label in enumerate(LABELS)}

# Runbook id prefix -> triage direction
RUNBOOK_CATEGORY = {
    "DEPLOY": "deployment_regression",
    "CAP": "capacity_saturation",
    "DEPN": "dependency_failure",
    "CFG": "configuration_issue",
    "GEN": "insufficient_evidence",
}

# Same Ollama models as L5 / HW5
EMBEDDING_MODEL = "hf.co/CompendiumLabs/bge-base-en-v1.5-gguf"
LOCAL_LLM = "hf.co/bartowski/Llama-3.2-1B-Instruct-GGUF"

SEED = 42

# Re-ranking floor (set a priori): the classifier adjusts the runbook ranking only when its top
# score is "more likely than not"; below it, runbooks are ranked by similarity alone.
RERANK_MIN_CONFIDENCE = 0.5
# Advice gate: 0 = advise whenever the classifier names a direction and ask only when it predicts
# insufficient_evidence. A 0.5 gate was tested and dropped: with gpt-4.1-mini it added follow-up
# questions without preventing wrong directions (reports/answer_results.md, cv_results.json).
ADVICE_MIN_CONFIDENCE = 0.0
