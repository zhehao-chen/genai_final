"""Load a trained triage classifier and score incident descriptions.

Both classifiers expose the same interface, so evaluation and the app do not care
which one is used:
    clf = load_classifier("mlp")          # or "tfidf"
    probs = clf.predict_proba(["Export failure rate rose ..."])   # (n, 5) softmax scores
    clf.threshold                          # abstention threshold chosen on validation
"""
import json
import pickle

import numpy as np
import torch
from torch import nn

from .config import LABELS, MODEL_DIR
from .embeddings import embed_texts


class TriageMLP(nn.Module):
    """Frozen BGE embedding (768) -> Dense(64) -> ReLU -> Dense(5) logits."""

    def __init__(self, input_dim, hidden_dim=64, n_classes=len(LABELS), dropout=0.2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, n_classes),
        )

    def forward(self, x):
        return self.net(x)  # logits; CrossEntropyLoss applies log-softmax itself


class TfidfClassifier:
    name = "tfidf"

    def __init__(self):
        with open(MODEL_DIR / "tfidf_lr.pkl", "rb") as f:
            self.pipeline = pickle.load(f)
        self.config = json.loads((MODEL_DIR / "tfidf_lr.json").read_text())
        assert self.config["labels"] == LABELS, "label order changed since training"
        self.threshold = self.config["threshold"]

    def predict_proba(self, texts):
        return self.pipeline.predict_proba(list(texts))


class MlpClassifier:
    name = "mlp"

    def __init__(self):
        self.config = json.loads((MODEL_DIR / "mlp.json").read_text())
        assert self.config["labels"] == LABELS, "label order changed since training"
        self.model = TriageMLP(self.config["input_dim"], self.config["hidden_dim"], dropout=self.config["dropout"])
        self.model.load_state_dict(torch.load(MODEL_DIR / "mlp.pt", weights_only=True))
        self.model.eval()
        self.threshold = self.config["threshold"]

    def predict_proba(self, texts):
        x = torch.from_numpy(embed_texts(list(texts), self.config["embedding_model"]))
        with torch.no_grad():
            return torch.softmax(self.model(x), dim=1).numpy()


def load_classifier(kind=None):
    """kind: 'tfidf', 'mlp', or None for the default chosen in models/default.json."""
    if kind is None:
        kind = json.loads((MODEL_DIR / "default.json").read_text())["classifier"]
    return {"tfidf": TfidfClassifier, "mlp": MlpClassifier}[kind]()


def top_k(probs_row, k=2):
    order = np.argsort(probs_row)[::-1][:k]
    return [(LABELS[i], float(probs_row[i])) for i in order]
