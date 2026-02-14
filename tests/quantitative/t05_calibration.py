"""
T-05  Prediction Confidence Calibration Analysis
==================================================
Computes ECE, plots reliability diagram data, and checks per-bin
calibration gaps.
"""
import numpy as np
from tests.base import BaseTest
from common.data_loader import DataLoader
from common.metrics import MetricsCalculator


class TestT05(BaseTest):
    test_id = "T-05"
    test_name = "Prediction Confidence Calibration"
    test_type = "quantitative"

    def run(self) -> dict:
        loader = DataLoader(self.cfg)
        mc = MetricsCalculator()

        split = loader.three_way_split()
        test_texts = split["test_texts"]
        test_labels = split["test_labels"]

        _, pred_probs = loader.predict_distilbert(test_texts)

        # ECE and per-bin stats
        ece, bins_info = mc.expected_calibration_error(
            test_labels, pred_probs, n_bins=10
        )

        # Confidence distribution summary
        confidences = np.max(pred_probs, axis=1)
        conf_stats = {
            "mean": round(float(confidences.mean()), 4),
            "median": round(float(np.median(confidences)), 4),
            "std": round(float(confidences.std()), 4),
            "min": round(float(confidences.min()), 4),
            "max": round(float(confidences.max()), 4),
        }

        # Per-bin check: gap > threshold
        max_gap = 0.0
        bin_violations = []
        for b in bins_info:
            if b["gap"] is not None:
                if b["gap"] > max_gap:
                    max_gap = b["gap"]
                if b["gap"] > self.thresholds["calibration_bin_dev_max"]:
                    bin_violations.append(b)

        passed = (
            ece <= self.thresholds["ece_max"]
            and len(bin_violations) == 0
        )

        return {
            "findings": {
                "ece": round(ece, 4),
                "calibration_bins": bins_info,
                "confidence_distribution": conf_stats,
                "max_bin_gap": round(max_gap, 4),
                "bins_violating_threshold": bin_violations,
            },
            "pass": passed,
            "details": (
                f"ECE: {ece:.4f} (threshold: <= {self.thresholds['ece_max']}). "
                f"Max bin gap: {max_gap:.4f} "
                f"(threshold: <= {self.thresholds['calibration_bin_dev_max']}). "
                f"Bin violations: {len(bin_violations)}. Pass: {passed}."
            ),
        }
