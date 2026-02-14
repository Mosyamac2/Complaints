"""
T-04  Class-Imbalance Impact: Natural vs Rebalanced Distribution
=================================================================
Evaluates the model on two test sets: one with the natural class
distribution and one rebalanced to match training distribution.
"""
import numpy as np
from sklearn.metrics import f1_score, accuracy_score

from tests.base import BaseTest
from common.data_loader import DataLoader
from common.metrics import MetricsCalculator


class TestT04(BaseTest):
    test_id = "T-04"
    test_name = "Imbalance Impact at Natural Distribution"
    test_type = "quantitative"

    def run(self) -> dict:
        loader = DataLoader(self.cfg)
        mc = MetricsCalculator()

        # Test set A: natural distribution (from proper split)
        split = loader.three_way_split()
        test_texts_natural = split["test_texts"]
        test_labels_natural = split["test_labels"]

        pred_natural, probs_natural = loader.predict_distilbert(test_texts_natural)
        report_natural = mc.full_report(
            test_labels_natural, pred_natural, loader.class_names
        )

        # Test set B: rebalanced (undersample credit_reporting in test set)
        cr_code = loader.label_map.get("credit_reporting", 1)
        factor = self.cfg["data"]["original_undersample_factor"]
        test_texts_bal, test_labels_bal = loader.undersample(
            test_texts_natural, test_labels_natural, cr_code, factor
        )
        pred_bal, _ = loader.predict_distilbert(test_texts_bal)
        report_bal = mc.full_report(
            test_labels_bal, pred_bal, loader.class_names
        )

        # Per-class F1 comparison
        comparison = {}
        for cls in loader.class_names:
            f1_nat = report_natural["per_class"].get(cls, {}).get("f1", 0)
            f1_bal = report_bal["per_class"].get(cls, {}).get("f1", 0)
            comparison[cls] = {
                "f1_natural": round(f1_nat, 4),
                "f1_rebalanced": round(f1_bal, 4),
                "delta": round(f1_nat - f1_bal, 4),
            }

        # Positive predictive value at natural prior
        ppv_natural = {}
        for i, cls in enumerate(loader.class_names):
            pred_cls_mask = pred_natural == i
            if pred_cls_mask.sum() > 0:
                ppv_natural[cls] = round(
                    float((test_labels_natural[pred_cls_mask] == i).mean()), 4
                )
            else:
                ppv_natural[cls] = None

        wf1_nat = report_natural["weighted_f1"]
        passed = wf1_nat >= self.thresholds["weighted_f1_natural_min"]

        return {
            "findings": {
                "natural_distribution": {
                    "n": len(test_labels_natural),
                    "accuracy": report_natural["accuracy"],
                    "macro_f1": report_natural["macro_f1"],
                    "weighted_f1": wf1_nat,
                },
                "rebalanced_distribution": {
                    "n": len(test_labels_bal),
                    "accuracy": report_bal["accuracy"],
                    "macro_f1": report_bal["macro_f1"],
                    "weighted_f1": report_bal["weighted_f1"],
                },
                "per_class_comparison": comparison,
                "ppv_at_natural_prior": ppv_natural,
            },
            "pass": passed,
            "details": (
                f"Weighted-F1 on natural distribution: {wf1_nat:.4f} "
                f"(threshold: >= {self.thresholds['weighted_f1_natural_min']}). "
                f"Macro-F1 natural: {report_natural['macro_f1']:.4f}, "
                f"rebalanced: {report_bal['macro_f1']:.4f}. "
                f"Pass: {passed}."
            ),
        }
