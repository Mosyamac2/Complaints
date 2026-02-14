"""
Shared metric computation utilities used across multiple tests.
"""
import numpy as np
from typing import Dict, List, Tuple
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    classification_report,
    confusion_matrix,
)


class MetricsCalculator:
    """Stateless helper for computing standard classification metrics."""

    @staticmethod
    def full_report(
        y_true: np.ndarray,
        y_pred: np.ndarray,
        class_names: List[str],
    ) -> dict:
        """Return a structured dict of all standard metrics."""
        report = classification_report(
            y_true, y_pred, target_names=class_names, output_dict=True, zero_division=0
        )
        cm = confusion_matrix(y_true, y_pred)
        return {
            "accuracy": float(accuracy_score(y_true, y_pred)),
            "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
            "weighted_f1": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
            "macro_precision": float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
            "macro_recall": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
            "per_class": {
                name: {
                    "precision": float(report[name]["precision"]),
                    "recall": float(report[name]["recall"]),
                    "f1": float(report[name]["f1-score"]),
                    "support": int(report[name]["support"]),
                }
                for name in class_names
                if name in report
            },
            "confusion_matrix": cm.tolist(),
        }

    @staticmethod
    def normalized_confusion_matrix(y_true, y_pred) -> np.ndarray:
        """Row-normalised confusion matrix (each row sums to 1)."""
        cm = confusion_matrix(y_true, y_pred)
        row_sums = cm.sum(axis=1, keepdims=True)
        row_sums = np.where(row_sums == 0, 1, row_sums)
        return cm / row_sums

    @staticmethod
    def top_confused_pairs(
        cm_norm: np.ndarray, class_names: List[str], top_n: int = 10
    ) -> List[dict]:
        """Return ranked list of off-diagonal confusion pairs."""
        pairs = []
        n = cm_norm.shape[0]
        for i in range(n):
            for j in range(n):
                if i != j:
                    pairs.append({
                        "true_class": class_names[i],
                        "predicted_class": class_names[j],
                        "error_rate": float(cm_norm[i, j]),
                    })
        pairs.sort(key=lambda x: x["error_rate"], reverse=True)
        return pairs[:top_n]

    @staticmethod
    def expected_calibration_error(
        y_true: np.ndarray,
        y_pred_probs: np.ndarray,
        n_bins: int = 10,
    ) -> Tuple[float, List[dict]]:
        """
        Compute ECE and per-bin calibration statistics.
        y_pred_probs: (n, n_classes) softmax probabilities.
        """
        confidences = np.max(y_pred_probs, axis=1)
        predictions = np.argmax(y_pred_probs, axis=1)
        correct = (predictions == y_true).astype(float)

        bin_boundaries = np.linspace(0.0, 1.0, n_bins + 1)
        ece = 0.0
        bins_info = []
        total = len(y_true)

        for i in range(n_bins):
            lo, hi = bin_boundaries[i], bin_boundaries[i + 1]
            mask = (confidences > lo) & (confidences <= hi)
            count = mask.sum()
            if count == 0:
                bins_info.append({
                    "bin": f"({lo:.1f}, {hi:.1f}]",
                    "count": 0,
                    "avg_confidence": None,
                    "avg_accuracy": None,
                    "gap": None,
                })
                continue
            avg_conf = float(confidences[mask].mean())
            avg_acc = float(correct[mask].mean())
            gap = abs(avg_acc - avg_conf)
            ece += (count / total) * gap
            bins_info.append({
                "bin": f"({lo:.1f}, {hi:.1f}]",
                "count": int(count),
                "avg_confidence": round(avg_conf, 4),
                "avg_accuracy": round(avg_acc, 4),
                "gap": round(gap, 4),
            })
        return float(ece), bins_info

    @staticmethod
    def bootstrap_metric(
        y_true: np.ndarray,
        y_pred: np.ndarray,
        metric_fn,
        n_iter: int = 2000,
        seed: int = 42,
        **metric_kwargs,
    ) -> dict:
        """Bootstrap a single metric. Returns mean, std, 95% CI."""
        rng = np.random.RandomState(seed)
        n = len(y_true)
        values = []
        for _ in range(n_iter):
            idx = rng.choice(n, size=n, replace=True)
            val = metric_fn(y_true[idx], y_pred[idx], **metric_kwargs)
            values.append(val)
        values = np.array(values)
        return {
            "mean": float(np.mean(values)),
            "std": float(np.std(values)),
            "ci_lower": float(np.percentile(values, 2.5)),
            "ci_upper": float(np.percentile(values, 97.5)),
        }

    @staticmethod
    def paired_bootstrap_test(
        y_true: np.ndarray,
        y_pred_a: np.ndarray,
        y_pred_b: np.ndarray,
        metric_fn,
        n_iter: int = 2000,
        seed: int = 42,
        **metric_kwargs,
    ) -> dict:
        """Two-sided paired bootstrap test: H0: metric(A) == metric(B)."""
        rng = np.random.RandomState(seed)
        n = len(y_true)
        diffs = []
        for _ in range(n_iter):
            idx = rng.choice(n, size=n, replace=True)
            val_a = metric_fn(y_true[idx], y_pred_a[idx], **metric_kwargs)
            val_b = metric_fn(y_true[idx], y_pred_b[idx], **metric_kwargs)
            diffs.append(val_a - val_b)
        diffs = np.array(diffs)
        observed = metric_fn(y_true, y_pred_a, **metric_kwargs) - metric_fn(
            y_true, y_pred_b, **metric_kwargs
        )
        p_value = float(np.mean(np.abs(diffs) >= np.abs(observed)))
        return {
            "observed_diff": float(observed),
            "mean_diff": float(np.mean(diffs)),
            "p_value": p_value,
            "ci_lower": float(np.percentile(diffs, 2.5)),
            "ci_upper": float(np.percentile(diffs, 97.5)),
        }
