"""Main model (stage 3): frozen BGE embeddings -> small PyTorch classifier head.

What is trained: ONLY the head (Dense(768->64), ReLU, Dense(64->5)). The BGE embedding
model is frozen; it runs once to turn each description into a 768-d vector.

Training loop (L2):
  1. embed the incident description (BGE via Ollama, cached)
  2. the head outputs 5 logits
  3. CrossEntropyLoss(logits, label) = -ln softmax(logits)[label]
     e.g. P(correct)=0.20 -> loss 1.61; P(correct)=0.80 -> loss 0.22
  4. loss.backward() computes gradients, Adam updates the head's weights
  5. after every epoch, evaluate on validation; keep the epoch with the best val Macro F1

Run:  python -m triage.train_mlp
"""
import json

import numpy as np
import torch
from sklearn.metrics import f1_score
from torch import nn

from .classifier import TriageMLP
from .config import EMBEDDING_MODEL, LABEL_TO_ID, LABELS, MODEL_DIR, REPORT_DIR, SEED
from .embeddings import embed_texts
from .metrics import apply_threshold, choose_threshold
from .split import load_split

HPARAMS = dict(hidden_dim=64, dropout=0.2, lr=1e-3, batch_size=16, max_epochs=40, weight_decay=1e-4)


def tensors(rows):
    x = torch.from_numpy(embed_texts([r["observations"] for r in rows]))
    y = torch.tensor([LABEL_TO_ID[r["triage_label"]] for r in rows])
    return x, y


def class_weights(y):
    """Inverse-frequency weights so the 47% insufficient_evidence class does not dominate."""
    counts = torch.bincount(y, minlength=len(LABELS)).float()
    return counts.sum() / (len(LABELS) * counts.clamp(min=1))


def fit_mlp(x_train, y_train, x_val=None, y_val=None, hp=HPARAMS, log=print):
    """Train the classifier head. With a validation set, keep the epoch with the best
    val Macro F1 (early-stopping style); without one (cross-validation), use the last epoch."""
    torch.manual_seed(SEED)
    model = TriageMLP(x_train.shape[1], hp["hidden_dim"], dropout=hp["dropout"])
    loss_fn = nn.CrossEntropyLoss(weight=class_weights(y_train))
    optimizer = torch.optim.Adam(model.parameters(), lr=hp["lr"], weight_decay=hp["weight_decay"])
    generator = torch.Generator().manual_seed(SEED)
    history, best = [], {"f1": -1, "epoch": hp["max_epochs"]}
    for epoch in range(1, hp["max_epochs"] + 1):
        model.train()
        order = torch.randperm(len(x_train), generator=generator)
        total = 0.0
        for start in range(0, len(order), hp["batch_size"]):
            idx = order[start:start + hp["batch_size"]]
            logits = model(x_train[idx])            # 1-2: vectors -> 5 logits
            loss = loss_fn(logits, y_train[idx])    # 3: cross-entropy on logits
            optimizer.zero_grad()
            loss.backward()                         # 4: gradients
            optimizer.step()                        #    Adam update of the head
            total += loss.item() * len(idx)
        record = {"epoch": epoch, "train_loss": total / len(x_train)}
        if x_val is not None:                       # 5: validation every epoch
            model.eval()
            with torch.no_grad():
                val_logits = model(x_val)
                record["val_loss"] = loss_fn(val_logits, y_val).item()
                record["val_macro_f1"] = f1_score(y_val, val_logits.argmax(1), average="macro")
            if record["val_macro_f1"] > best["f1"]:
                best = {"f1": record["val_macro_f1"], "epoch": epoch,
                        "state": {k: v.clone() for k, v in model.state_dict().items()}}
            log(f"epoch {epoch:2d}  train loss {record['train_loss']:.3f}  val loss {record['val_loss']:.3f}  "
                f"val Macro F1 {record['val_macro_f1']:.3f}")
        history.append(record)
    if "state" in best:
        model.load_state_dict(best["state"])
    model.eval()
    return model, history, best


def main():
    np.random.seed(SEED)
    x_train, y_train = tensors(load_split("train"))
    x_val, y_val = tensors(load_split("val"))
    print(f"train {tuple(x_train.shape)}, val {tuple(x_val.shape)}  (embedding: {EMBEDDING_MODEL})")

    model, history, best = fit_mlp(x_train, y_train, x_val, y_val)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Trainable parameters (classifier head only): {n_params}")
    with torch.no_grad():
        val_probs = torch.softmax(model(x_val), 1).numpy()   # Softmax only for scores/threshold
    threshold, f1_thr = choose_threshold(val_probs, y_val.numpy())
    cv_file = REPORT_DIR / "cv_results.json"
    if cv_file.exists():  # threshold chosen on out-of-fold predictions (324 rows) is more stable
        threshold = json.loads(cv_file.read_text())["thresholds"]["mlp"]["threshold"]
        f1_thr = f1_score(y_val, apply_threshold(val_probs, threshold), average="macro")
        print(f"Using abstain threshold {threshold} from grouped cross-validation")
    print(f"Best epoch {best['epoch']} (val Macro F1 {best['f1']:.3f}); abstain threshold {threshold} "
          f"(val Macro F1 with threshold {f1_thr:.3f})")

    MODEL_DIR.mkdir(exist_ok=True)
    torch.save(model.state_dict(), MODEL_DIR / "mlp.pt")
    (MODEL_DIR / "mlp.json").write_text(json.dumps({
        "classifier": "mlp", "labels": LABELS, "embedding_model": EMBEDDING_MODEL,
        "input_dim": int(x_train.shape[1]), **HPARAMS, "trainable_parameters": n_params,
        "best_epoch": best["epoch"], "val_macro_f1": best["f1"], "threshold": threshold,
        "val_macro_f1_with_threshold": f1_thr, "seed": SEED,
    }, indent=2))
    REPORT_DIR.mkdir(exist_ok=True)
    (REPORT_DIR / "mlp_history.json").write_text(json.dumps(history, indent=2))
    print(f"Saved {MODEL_DIR / 'mlp.pt'} and training history")


if __name__ == "__main__":
    main()
