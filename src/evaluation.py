"""
Evaluation Module
=================
Model comparison: ROC curves, PR curves, confusion matrices,
and classification reports.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    roc_curve, precision_recall_curve,
    confusion_matrix, classification_report,
)


def plot_roc_curves(results: dict, target_name: str, ax=None):
    """Plot ROC curves for all models on one axis."""
    if ax is None:
        fig, ax = plt.subplots(figsize=(9, 7))

    for name, res in results.items():
        fpr, tpr, _ = roc_curve(res["y_test"], res["y_prob"])
        ax.plot(fpr, tpr, label=f'{name} (AUC={res["auc_roc"]:.3f})', linewidth=2)

    ax.plot([0, 1], [0, 1], "k--", alpha=0.4)
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title(f"ROC Curves — {target_name}", fontweight="bold")
    ax.legend(loc="lower right")
    return ax


def plot_pr_curves(results: dict, target_name: str, ax=None):
    """Plot Precision-Recall curves for all models."""
    if ax is None:
        fig, ax = plt.subplots(figsize=(9, 7))

    for name, res in results.items():
        precision, recall, _ = precision_recall_curve(res["y_test"], res["y_prob"])
        ax.plot(recall, precision, label=f'{name} (AP={res["avg_precision"]:.3f})', linewidth=2)

    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title(f"Precision-Recall Curves — {target_name}", fontweight="bold")
    ax.legend(loc="upper right")
    return ax


def show_best_model_report(results: dict, target_name: str):
    """Print classification report and plot confusion matrix for best model."""
    best_name = max(results, key=lambda k: results[k]["auc_roc"])
    best = results[best_name]

    print(f"\nBEST MODEL for {target_name}: {best_name} (AUC={best['auc_roc']:.4f})")
    print(classification_report(best["y_test"], best["y_pred"]))

    fig, ax = plt.subplots(figsize=(6, 5))
    cm = confusion_matrix(best["y_test"], best["y_pred"])
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title(f"{best_name} — {target_name}", fontweight="bold")
    plt.tight_layout()
    plt.show()
