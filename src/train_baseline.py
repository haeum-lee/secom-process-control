from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    precision_recall_curve,
    precision_score,
    recall_score,
)

from pipeline import get_processed_data

FIGURE = Path(__file__).resolve().parents[1] / "pr_curve_baseline_classweighted.png"


def select_threshold(y_val, probabilities):
    """Maximize validation F2 to weight recall more heavily than precision."""
    precision, recall, thresholds = precision_recall_curve(y_val, probabilities)
    precision, recall = precision[:-1], recall[:-1]
    denominator = 4 * precision + recall
    f2 = np.divide(
        5 * precision * recall, denominator,
        out=np.zeros_like(denominator), where=denominator > 0,
    )
    # Break ties in favor of the higher threshold to limit alerts.
    chosen = np.flatnonzero(np.isclose(f2, f2.max()))[-1]
    return thresholds[chosen], precision, recall, thresholds


def report_threshold(y, probabilities, threshold):
    predicted = np.where(probabilities >= threshold, 1, -1)
    tn, fp, fn, tp = confusion_matrix(y, predicted, labels=[-1, 1]).ravel()
    precision = precision_score(y, predicted, zero_division=0)
    recall = recall_score(y, predicted, zero_division=0)
    print(
        f"Threshold {threshold:.6f}: precision={precision:.4f}, recall={recall:.4f}, "
        f"TP={tp}, FP={fp}, FN={fn}, TN={tn}"
    )


def plot_results(precision, recall, thresholds, chosen, y_test, test_probabilities):
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6), layout="constrained")
    ax = axes[0]
    ax.plot(thresholds, precision, label="Precision", color="#007f74")
    ax.plot(thresholds, recall, label="Recall", color="#345e88")
    ax.axvline(chosen, linestyle="--", color="#a14e30", label=f"Selected cutoff {chosen:.3f}")
    ax.set(title="Validation set · threshold selection", xlabel="Decision threshold", ylabel="Score")
    ax.legend(frameon=False)

    ax = axes[1]
    test_p, test_r, _ = precision_recall_curve(y_test, test_probabilities)
    ap = average_precision_score(y_test, test_probabilities)
    ax.step(test_r, test_p, where="post", color="#007f74", label=f"Test AP {ap:.3f}")
    ax.axhline(y_test.eq(1).mean(), linestyle="--", color="#6c7276", label="Test failure rate")
    ax.set(title="Later test set · precision–recall", xlabel="Failure recall", ylabel="Failure precision")
    ax.legend(frameon=False)
    for ax in axes:
        ax.set_ylim(0, 1.05)
        ax.grid(alpha=0.2)
        ax.spines[["right", "top"]].set_visible(False)
    fig.savefig(FIGURE, dpi=170)
    plt.close(fig)


def main():
    (X_train, y_train), (X_val, y_val), (X_test, y_test) = get_processed_data()
    model = RandomForestClassifier(n_estimators=200, class_weight="balanced", random_state=42)
    model.fit(X_train, y_train)
    val_probabilities = model.predict_proba(X_val)[:, 1]
    chosen, precision, recall, thresholds = select_threshold(y_val, val_probabilities)

    test_probabilities = model.predict_proba(X_test)[:, 1]
    print("Validation operating point")
    report_threshold(y_val, val_probabilities, chosen)
    print(f"Test average precision: {average_precision_score(y_test, test_probabilities):.4f}")
    print(f"Test failure rate: {y_test.eq(1).mean():.4f}")
    print("Test operating points")
    report_threshold(y_test, test_probabilities, 0.5)
    report_threshold(y_test, test_probabilities, chosen)
    plot_results(precision, recall, thresholds, chosen, y_test, test_probabilities)


if __name__ == "__main__":
    main()
