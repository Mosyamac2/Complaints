"""
T-06  Low-Confidence and Ambiguous Prediction Analysis
========================================================
Identifies predictions where the model is uncertain and characterises
the ambiguous population.
"""
import numpy as np
from sklearn.metrics import accuracy_score

from tests.base import BaseTest
from common.data_loader import DataLoader


class TestT06(BaseTest):
    test_id = "T-06"
    test_name = "Low-Confidence / Ambiguous Zone"
    test_type = "quantitative"

    def run(self) -> dict:
        loader = DataLoader(self.cfg)

        split = loader.three_way_split()
        test_texts = split["test_texts"]
        test_labels = split["test_labels"]

        pred_labels, pred_probs = loader.predict_distilbert(test_texts)
        n = len(test_labels)

        # Confidence = max softmax
        confidences = np.max(pred_probs, axis=1)

        # Top-2 gap
        sorted_probs = np.sort(pred_probs, axis=1)[:, ::-1]
        top2_gap = sorted_probs[:, 0] - sorted_probs[:, 1]

        # Ambiguous: max_conf < 0.5 OR top2_gap < 0.2
        ambiguous_mask = (confidences < 0.5) | (top2_gap < 0.2)
        confident_mask = ~ambiguous_mask

        n_ambig = int(ambiguous_mask.sum())
        pct_ambig = round(100.0 * n_ambig / n, 2)

        acc_ambig = (
            float(accuracy_score(test_labels[ambiguous_mask], pred_labels[ambiguous_mask]))
            if n_ambig > 0 else None
        )
        acc_confident = (
            float(accuracy_score(test_labels[confident_mask], pred_labels[confident_mask]))
            if confident_mask.sum() > 0 else None
        )

        # Class distribution of ambiguous predictions (true labels)
        ambig_class_dist = {}
        if n_ambig > 0:
            for i, name in enumerate(loader.class_names):
                count = int((test_labels[ambiguous_mask] == i).sum())
                ambig_class_dist[name] = count

        # Sample some ambiguous cases for qualitative review
        ambig_samples = []
        ambig_indices = np.where(ambiguous_mask)[0]
        rng = np.random.RandomState(42)
        sample_idx = rng.choice(
            ambig_indices, size=min(30, len(ambig_indices)), replace=False
        )
        for idx in sample_idx:
            ambig_samples.append({
                "text_preview": str(test_texts[idx])[:200],
                "true_class": loader.inv_label_map[int(test_labels[idx])],
                "predicted_class": loader.inv_label_map[int(pred_labels[idx])],
                "confidence": round(float(confidences[idx]), 4),
                "top2_gap": round(float(top2_gap[idx]), 4),
            })

        passed = (
            pct_ambig <= self.thresholds["ambiguous_zone_max_pct"] * 100
            and (acc_confident is None or acc_confident >= self.thresholds["confident_accuracy_min"])
        )

        return {
            "findings": {
                "total_test_samples": n,
                "n_ambiguous": n_ambig,
                "pct_ambiguous": pct_ambig,
                "accuracy_ambiguous": round(acc_ambig, 4) if acc_ambig else None,
                "accuracy_confident": round(acc_confident, 4) if acc_confident else None,
                "ambiguous_class_distribution": ambig_class_dist,
                "ambiguous_samples": ambig_samples[:10],
            },
            "pass": passed,
            "details": (
                f"Ambiguous predictions: {n_ambig}/{n} ({pct_ambig}%). "
                f"Accuracy on confident subset: {acc_confident}. "
                f"Accuracy on ambiguous subset: {acc_ambig}. "
                f"Pass: {passed}."
            ),
        }
