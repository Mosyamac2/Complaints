"""
T-01  Per-Class Precision, Recall, F1 on a Properly Held-Out Test Set
======================================================================
Creates a proper 3-way split, retrains (or evaluates the existing model),
and reports unbiased per-class metrics at the natural class distribution.
"""
import numpy as np
from tests.base import BaseTest
from common.data_loader import DataLoader
from common.metrics import MetricsCalculator


class TestT01(BaseTest):
    test_id = "T-01"
    test_name = "Per-Class Metrics (Unbiased)"
    test_type = "quantitative"

    def run(self) -> dict:
        loader = DataLoader(self.cfg)
        mc = MetricsCalculator()

        # 1. Proper 3-way stratified split (natural distribution preserved in test)
        split = loader.three_way_split()
        test_texts = split["test_texts"]
        test_labels = split["test_labels"]

        # 2. Predict with DistilBERT
        pred_labels, pred_probs = loader.predict_distilbert(test_texts)

        # 3. Metrics
        report = mc.full_report(test_labels, pred_labels, loader.class_names)

        # 4. Threshold checks
        macro_f1 = report["macro_f1"]
        per_class_f1 = {
            name: info["f1"] for name, info in report["per_class"].items()
        }
        min_class_f1 = min(per_class_f1.values()) if per_class_f1 else 0

        passed = (
            macro_f1 >= self.thresholds["macro_f1_min"]
            and min_class_f1 >= self.thresholds["per_class_f1_min"]
        )

        # 5. Compare with originally reported metrics
        originally_reported = {
            "accuracy": 0.8310,
            "macro_f1": 0.8331,
        }
        bias_estimate = originally_reported["macro_f1"] - macro_f1

        return {
            "findings": {
                "test_set_size": len(test_labels),
                "class_distribution_in_test": {
                    loader.inv_label_map[i]: int((test_labels == i).sum())
                    for i in range(len(loader.label_map))
                },
                "accuracy": report["accuracy"],
                "macro_f1": macro_f1,
                "weighted_f1": report["weighted_f1"],
                "per_class": report["per_class"],
                "originally_reported_macro_f1": originally_reported["macro_f1"],
                "estimated_optimistic_bias": round(bias_estimate, 4),
            },
            "pass": passed,
            "details": (
                f"Macro-F1 on unbiased test set: {macro_f1:.4f} "
                f"(threshold: >= {self.thresholds['macro_f1_min']}). "
                f"Min per-class F1: {min_class_f1:.4f} "
                f"(threshold: >= {self.thresholds['per_class_f1_min']}). "
                f"Estimated optimistic bias from test-as-val: {bias_estimate:+.4f}. "
                f"Pass: {passed}."
            ),
        }
