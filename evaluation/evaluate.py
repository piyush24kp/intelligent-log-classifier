"""Evaluate the hybrid classifier on the test set and report metrics."""
from __future__ import annotations
import os
import sys
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from config import DATA_DIR, CLASSES
from pipeline.hybrid_classifier import HybridClassifier


def run_evaluation(test_csv: str | None = None, save_dir: str | None = None):
    test_csv = test_csv or os.path.join(DATA_DIR, "processed", "test.csv")
    save_dir = save_dir or os.path.join(os.path.dirname(os.path.dirname(__file__)), "evaluation", "results")
    os.makedirs(save_dir, exist_ok=True)

    df = pd.read_csv(test_csv)
    clf = HybridClassifier()

    print(f"Classifying {len(df)} test samples...")
    results = clf.classify_batch(df["text"].tolist())

    df["predicted"] = [r.label for r in results]
    df["confidence"] = [r.confidence for r in results]
    df["method"] = [r.method for r in results]

    # Classification report
    print("\n=== Classification Report ===")
    report = classification_report(df["label"], df["predicted"], target_names=CLASSES)
    print(report)

    # Tier breakdown
    tier_counts = df["method"].value_counts()
    print("=== Tier Breakdown ===")
    for method, count in tier_counts.items():
        print(f"  {method:8s}: {count:4d}  ({count/len(df)*100:.1f}%)")

    # Save results CSV
    df.to_csv(os.path.join(save_dir, "predictions.csv"), index=False)

    # Confusion matrix plot
    cm = confusion_matrix(df["label"], df["predicted"], labels=CLASSES)
    fig, ax = plt.subplots(figsize=(7, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=CLASSES, yticklabels=CLASSES, ax=ax)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title("Confusion Matrix — Hybrid Classifier")
    plt.tight_layout()
    cm_path = os.path.join(save_dir, "confusion_matrix.png")
    fig.savefig(cm_path, dpi=150)
    plt.close(fig)
    print(f"\nConfusion matrix saved to {cm_path}")

    # Tier breakdown pie chart
    fig2, ax2 = plt.subplots(figsize=(5, 5))
    tier_counts.plot.pie(ax=ax2, autopct="%1.1f%%", startangle=90,
                         colors=["#2ecc71", "#3498db", "#e74c3c"])
    ax2.set_ylabel("")
    ax2.set_title("Classification Tier Usage")
    pie_path = os.path.join(save_dir, "tier_breakdown.png")
    fig2.savefig(pie_path, dpi=150)
    plt.close(fig2)
    print(f"Tier breakdown chart saved to {pie_path}")

    return df


if __name__ == "__main__":
    run_evaluation()
