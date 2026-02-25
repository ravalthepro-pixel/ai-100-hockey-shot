import json
import os
import numpy as np
import torch
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix, roc_curve

def evaluate(model, X_test, y_test, out_dir="outputs"):
    os.makedirs(out_dir, exist_ok=True)

    model.eval()
    X = torch.tensor(X_test, dtype=torch.float32)

    with torch.no_grad():
        logits = model(X).numpy().reshape(-1)
        probs = 1 / (1 + np.exp(-logits))

    preds = (probs >= 0.5).astype(int)

    acc = accuracy_score(y_test, preds)
    prec = precision_score(y_test, preds, zero_division=0)
    rec = recall_score(y_test, preds, zero_division=0)
    f1 = f1_score(y_test, preds, zero_division=0)

    # roc-auc requires both classes
    auc = roc_auc_score(y_test, probs) if len(set(y_test)) > 1 else float("nan")

    cm = confusion_matrix(y_test, preds)

    # confusion matrix plot
    plt.figure()
    plt.imshow(cm)
    plt.title("Confusion Matrix")
    plt.xlabel("Predicted")
    plt.ylabel("True")
    for (i, j), v in np.ndenumerate(cm):
        plt.text(j, i, str(v), ha="center", va="center")
    plt.savefig(os.path.join(out_dir, "confusion_matrix.png"), dpi=200, bbox_inches="tight")
    plt.close()

    # roc curve plot
    if len(set(y_test)) > 1:
        fpr, tpr, _ = roc_curve(y_test, probs)
        plt.figure()
        plt.plot(fpr, tpr)
        plt.plot([0,1], [0,1], linestyle="--")
        plt.title("ROC Curve")
        plt.xlabel("False Positive Rate")
        plt.ylabel("True Positive Rate")
        plt.savefig(os.path.join(out_dir, "roc_curve.png"), dpi=200, bbox_inches="tight")
        plt.close()

    metrics = {
        "accuracy": float(acc),
        "precision": float(prec),
        "recall": float(rec),
        "f1": float(f1),
        "roc_auc": float(auc) if auc==auc else None,  # NaN -> None
        "confusion_matrix": cm.tolist(),
    }

    with open(os.path.join(out_dir, "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)

    print(json.dumps(metrics, indent=2))
    return metrics
