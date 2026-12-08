"""Pick a recall-favouring threshold on VAL, then report on held-out TEST sets."""
import argparse
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (
    ConfusionMatrixDisplay, classification_report, confusion_matrix,
    precision_recall_fscore_support, roc_auc_score, roc_curve,
)
from tensorflow import keras

from train import load_split


def predict(model, ds):
    y_true = np.concatenate([y.numpy().ravel() for _, y in ds])
    y_prob = model.predict(ds, verbose=0).ravel()
    return y_true, y_prob


def pick_threshold(y_true, y_prob, target_recall):
    """Highest threshold that still keeps recall >= target (fewest false alarms)."""
    best = 0.5
    for t in np.linspace(0.01, 0.50, 50):
        pred = (y_prob >= t).astype(int)
        _, r, _, _ = precision_recall_fscore_support(
            y_true, pred, average="binary", zero_division=0)
        if r >= target_recall:
            best = float(t)
    return best


def report(name, y, p, threshold, out):
    pred = (p >= threshold).astype(int)
    print(f"\n===== {name} @ threshold {threshold:.2f} =====")
    print(classification_report(y, pred, target_names=["no_fire", "fire"], digits=3))
    auc = roc_auc_score(y, p)
    print("ROC-AUC:", round(auc, 4))
    cm = confusion_matrix(y, pred)
    print("Confusion matrix [[TN FP] [FN TP]]:\n", cm)

    tag = name.replace(" ", "_")
    ConfusionMatrixDisplay(cm, display_labels=["no_fire", "fire"]).plot(cmap="Oranges")
    plt.title(f"{name} (threshold={threshold:.2f})")
    plt.savefig(os.path.join(out, f"confusion_{tag}.png"), dpi=150, bbox_inches="tight")
    plt.close()

    fpr, tpr, _ = roc_curve(y, p)
    plt.plot(fpr, tpr, label=f"AUC={auc:.3f}")
    plt.plot([0, 1], [0, 1], "--", color="gray")
    plt.xlabel("False positive rate"); plt.ylabel("Recall"); plt.legend()
    plt.title(f"ROC - {name}")
    plt.savefig(os.path.join(out, f"roc_{tag}.png"), dpi=150, bbox_inches="tight")
    plt.close()

    prec, rec, f1, _ = precision_recall_fscore_support(y, pred, average="binary")
    return {"precision": prec, "recall": rec, "f1": f1, "roc_auc": float(auc),
            "confusion_matrix": cm.tolist()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--official", default="data_official")
    ap.add_argument("--model", default="models/fire_model.keras")
    ap.add_argument("--out", default="models")
    ap.add_argument("--target-recall", type=float, default=0.95)
    args = ap.parse_args()

    model = keras.models.load_model(args.model)
    yv, pv = predict(model, load_split(f"{args.data}/val", 32, False))
    threshold = pick_threshold(yv, pv, args.target_recall)
    print(f"Threshold chosen on VAL (recall >= {args.target_recall}): {threshold:.2f}")

    results = {"threshold": threshold}
    yt, pt = predict(model, load_split(f"{args.data}/test", 32, False))
    results["held_out_split_test"] = report("Held-out split test", yt, pt, threshold, args.out)

    if os.path.isdir(f"{args.official}/test"):
        yo, po = predict(model, load_split(f"{args.official}/test", 32, False))
        results["official_testing_set"] = report("Official Testing set", yo, po, threshold, args.out)

    with open(os.path.join(args.out, "threshold.json"), "w") as f:
        json.dump({"threshold": threshold}, f)
    with open(os.path.join(args.out, "metrics.json"), "w") as f:
        json.dump(results, f, indent=2)
    print("\nSaved threshold.json, metrics.json and plots in", args.out)


if __name__ == "__main__":
    main()
