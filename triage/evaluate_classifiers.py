"""Compare the two classifiers on held-out data (stage 3 / report section 1).

* The default classifier for the app is chosen by VALIDATION Macro F1, before looking at test.
* Results are reported separately for the simulated test families and the handwritten
  free-form cases (different wording than the generator's templates).

Writes reports/classifier_results.json, reports/classifier_results.md and figures.
Run:  python -m triage.evaluate_classifiers
"""
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .classifier import load_classifier
from .config import FIG_DIR, HANDWRITTEN_FILE, LABEL_TO_ID, LABELS, MODEL_DIR, REPORT_DIR
from .metrics import INSUFFICIENT, apply_threshold, report
from .split import load_split

SHORT = {"deployment_regression": "deploy", "capacity_saturation": "capacity",
         "dependency_failure": "dependency", "configuration_issue": "config",
         "insufficient_evidence": "insufficient"}
# Reference palette (dataviz skill): series slot 1 / 2, text inks, recessive grid
BLUE, ORANGE, TEXT, TEXT2, GRID = "#257de0", "#f47230", "#191919", "#666666", "#e5e5e5"
NAMES = {"tfidf": "TF-IDF + LR", "mlp": "BGE + MLP"}


ANALYSED_GATE = 0.5   # the advice gate that was tested (the app uses none, see triage/config.py)


def decision_summary(y, pred, confidence, gate):
    """What the app does: advise (definite direction, score >= gate) or ask a follow-up."""
    y, pred = np.asarray(y), np.asarray(pred)
    advise = (pred != INSUFFICIENT) & (confidence >= gate)
    definite = y != INSUFFICIENT
    return {"gate": gate, "n_definite": int(definite.sum()), "n_insufficient": int((~definite).sum()),
            "definite_correct_advice": int((advise & definite & (pred == y)).sum()),
            "definite_wrong_advice": int((advise & definite & (pred != y)).sum()),
            "definite_asked": int((~advise & definite).sum()),
            "insufficient_asked": int((~advise & ~definite).sum()),
            "insufficient_advised": int((advise & ~definite).sum())}


def load_handwritten():
    with open(HANDWRITTEN_FILE, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def style(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=TEXT2, labelsize=9)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def plot_history():
    history = json.loads((REPORT_DIR / "mlp_history.json").read_text())
    best = json.loads((MODEL_DIR / "mlp.json").read_text())["best_epoch"]
    epochs = [h["epoch"] for h in history]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 3.6))
    for key, color, label in (("train_loss", BLUE, "train loss"), ("val_loss", ORANGE, "validation loss")):
        values = [h[key] for h in history]
        ax1.plot(epochs, values, color=color, linewidth=2, label=label)
        ax1.annotate(label, (epochs[-1], values[-1]), xytext=(4, 0), textcoords="offset points",
                     color=TEXT, fontsize=9, va="center")
    ax1.set_title("Cross-entropy loss per epoch", color=TEXT, fontsize=11, loc="left")
    ax1.set_xlabel("epoch", color=TEXT2)
    ax1.legend(frameon=False, fontsize=9, labelcolor=TEXT)
    ax2.plot(epochs, [h["val_macro_f1"] for h in history], color=BLUE, linewidth=2)
    ax2.axvline(best, color=TEXT2, linewidth=1, linestyle="--")
    ax2.annotate(f"saved: epoch {best}", (best, 0.05), xytext=(-4, 0), textcoords="offset points",
                 ha="right", color=TEXT2, fontsize=9)
    ax2.set_ylim(0, 1)
    ax2.set_title("Validation Macro F1 (BGE + MLP)", color=TEXT, fontsize=11, loc="left")
    ax2.set_xlabel("epoch", color=TEXT2)
    for ax in (ax1, ax2):
        style(ax)
        ax.set_xlim(1, epochs[-1] + 6)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "mlp_training_curves.png", dpi=160)
    plt.close(fig)


def plot_confusions(results, dataset):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.4))
    ticks = [SHORT[label] for label in LABELS]
    for ax, kind in zip(axes, ("tfidf", "mlp")):
        cm = np.array(results[kind][dataset]["confusion_matrix"])
        ax.imshow(cm, cmap="Blues", vmin=0, vmax=max(cm.max(), 1))
        for i in range(len(LABELS)):
            for j in range(len(LABELS)):
                ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=9,
                        color="white" if cm[i, j] > cm.max() * 0.6 else TEXT)
        ax.set_xticks(range(len(LABELS)), ticks, rotation=35, ha="right", fontsize=9, color=TEXT2)
        ax.set_yticks(range(len(LABELS)), ticks, fontsize=9, color=TEXT2)
        ax.set_xlabel("predicted", color=TEXT2)
        ax.set_ylabel("true label", color=TEXT2)
        f1 = results[kind][dataset]["macro_f1"]
        ax.set_title(f"{NAMES[kind]} (Macro F1 {f1:.2f})", color=TEXT, fontsize=11, loc="left")
        for spine in ax.spines.values():
            spine.set_visible(False)
    fig.suptitle(f"Confusion matrix: {dataset} set", color=TEXT, fontsize=12, x=0.02, ha="left")
    fig.tight_layout()
    fig.savefig(FIG_DIR / f"confusion_{dataset}.png", dpi=160)
    plt.close(fig)


def fmt(x):
    return "n/a" if x is None else f"{x:.2f}"


def markdown_table(results, datasets):
    lines = ["| Classifier | Set | n | Accuracy | Macro F1 | " + " | ".join(f"Recall {SHORT[l]}" for l in LABELS)
             + " | insufficient→definite | definite→insufficient |",
             "|" + "---|" * (7 + len(LABELS))]
    for kind in ("tfidf", "mlp"):
        for ds in datasets:
            r = results[kind][ds]
            lines.append(f"| {NAMES[kind]} | {ds} | {r['n']} | {r['accuracy']:.2f} | **{r['macro_f1']:.2f}** | "
                         + " | ".join(fmt(r["recall"][l]) for l in LABELS)
                         + f" | {fmt(r['insufficient_called_definite'])} | {fmt(r['definite_called_insufficient'])} |")
    return "\n".join(lines)


def main():
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    datasets = {"val": load_split("val"), "test": load_split("test"), "handwritten": load_handwritten()}
    results, errors = {}, {}
    for kind in ("tfidf", "mlp"):
        clf = load_classifier(kind)
        results[kind], errors[kind] = {}, {}
        for name, rows in datasets.items():
            probs = clf.predict_proba([r["observations"] for r in rows])
            pred = apply_threshold(probs, clf.threshold)
            y = [LABEL_TO_ID[r["triage_label"]] for r in rows]
            results[kind][name] = report(y, pred)
            results[kind][name]["decision"] = {
                "no_gate": decision_summary(y, pred, probs.max(1), 0.0),
                "with_gate": decision_summary(y, pred, probs.max(1), ANALYSED_GATE)}
            errors[kind][name] = [{
                "incident_id": r["incident_id"], "scenario_family": r["scenario_family"],
                "snapshot_minute": r.get("snapshot_minute"), "true": r["triage_label"],
                "pred": LABELS[p], "confidence": round(float(probs[i].max()), 3),
                "observations": r["observations"],
            } for i, (r, p) in enumerate(zip(rows, pred)) if LABELS[p] != r["triage_label"]]

    # Model selection never uses test: grouped CV (triage/cross_validate.py) if it was run,
    # otherwise validation Macro F1.
    default_file = MODEL_DIR / "default.json"
    if default_file.exists() and "CV" in json.loads(default_file.read_text()).get("selected_by", ""):
        selection = json.loads(default_file.read_text())
    else:
        selection = {"classifier": max(("tfidf", "mlp"), key=lambda k: results[k]["val"]["macro_f1"]),
                     "selected_by": "validation Macro F1"}
        default_file.write_text(json.dumps(selection, indent=2))
    default = selection["classifier"]

    (REPORT_DIR / "classifier_results.json").write_text(json.dumps(results, indent=2))
    (REPORT_DIR / "classifier_errors.json").write_text(json.dumps(errors, indent=2, ensure_ascii=False))
    md = ["# Classifier results", "",
          f"Default classifier for the app: **{NAMES[default]}** (selected by {selection['selected_by']}).", "",
          markdown_table(results, ["val", "test", "handwritten"]), "",
          "* insufficient→definite: share of insufficient_evidence snapshots that were pushed to a definite direction.",
          "* definite→insufficient: share of snapshots with enough evidence where the system would ask a follow-up instead.",
          "", f"## App decision with the default classifier: advise vs ask (tested gate = top score >= {ANALYSED_GATE})", "",
          "| Set | Gate | Definite: correct advice | Definite: wrong advice | Definite: asked | "
          "Insufficient: asked | Insufficient: advised |", "|---|---|---|---|---|---|---|"]
    for ds in ("val", "test", "handwritten"):
        for key in ("no_gate", "with_gate"):
            d = results[default][ds]["decision"][key]
            md.append(f"| {ds} | {d['gate']:g} | {d['definite_correct_advice']}/{d['n_definite']} | "
                      f"{d['definite_wrong_advice']}/{d['n_definite']} | {d['definite_asked']}/{d['n_definite']} | "
                      f"{d['insufficient_asked']}/{d['n_insufficient']} | {d['insufficient_advised']}/{d['n_insufficient']} |")
    md += ["", "![training curves](figures/mlp_training_curves.png)", "",
          "![test confusion](figures/confusion_test.png)", "", "![handwritten confusion](figures/confusion_handwritten.png)"]
    (REPORT_DIR / "classifier_results.md").write_text("\n".join(md) + "\n")

    plot_history()
    for ds in ("test", "handwritten"):
        plot_confusions(results, ds)
    print("\n".join(md[:5]))
    print(f"\nWrote {REPORT_DIR / 'classifier_results.md'} and figures in {FIG_DIR}")


if __name__ == "__main__":
    main()
