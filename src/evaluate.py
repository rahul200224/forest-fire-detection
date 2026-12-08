"""Run:  python -m src.evaluate"""
import numpy as np
import tensorflow as tf
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
from src.config import *
from src.data import load_split


def main():
    test_ds = load_split("test", False)          # shuffle=False so labels line up
    model = tf.keras.models.load_model(MODEL_PATH)

    y_true = np.concatenate([y.numpy() for _, y in test_ds]).ravel().astype(int)
    y_prob = model.predict(test_ds).ravel()
    y_pred = (y_prob >= THRESHOLD).astype(int)

    print(classification_report(y_true, y_pred, target_names=CLASS_NAMES))
    print("ROC-AUC:", round(roc_auc_score(y_true, y_prob), 4))

    cm = confusion_matrix(y_true, y_pred)
    sns.heatmap(cm, annot=True, fmt="d", cmap="Reds",
                xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES)
    plt.xlabel("Predicted"); plt.ylabel("Actual"); plt.title("Confusion matrix")
    plt.savefig("reports/confusion_matrix.png", dpi=150, bbox_inches="tight")
    print("Saved reports/confusion_matrix.png")


if __name__ == "__main__":
    main()
