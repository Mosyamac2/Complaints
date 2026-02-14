"""
T-02  Confusion Matrix Analysis with Normalised Error Rates
=============================================================
Computes raw and row-normalised confusion matrices, identifies
the top-10 most confused class pairs.
"""
import numpy as np
from tests.base import BaseTest
from common.data_loader import DataLoader
from common.metrics import MetricsCalculator


class TestT02(BaseTest):
    test_id = "T-02"
    test_name = "Confusion Matrix Analysis"
    test_type = "quantitative"

    def run(self) -> dict:
        loader = DataLoader(self.cfg)
        mc = MetricsCalculator()

        split = loader.three_way_split()
        test_texts = split["test_texts"]
        test_labels = split["test_labels"]

        pred_labels, _ = loader.predict_distilbert(test_texts)

        # Raw and normalised confusion matrices
        from sklearn.metrics import confusion_matrix

        cm_raw = confusion_matrix(test_labels, pred_labels)
        cm_norm = mc.normalized_confusion_matrix(test_labels, pred_labels)
        class_names = loader.class_names

        # Top confused pairs
        top_pairs = mc.top_confused_pairs(cm_norm, class_names, top_n=10)

        # Threshold check: no off-diagonal cell > 15%
        max_off_diag = 0.0
        violations = []
        n = cm_norm.shape[0]
        for i in range(n):
            for j in range(n):
                if i != j:
                    rate = cm_norm[i, j]
                    if rate > max_off_diag:
                        max_off_diag = rate
                    if rate > self.thresholds["confusion_off_diag_max"]:
                        violations.append({
                            "true": class_names[i],
                            "predicted": class_names[j],
                            "rate": round(float(rate), 4),
                        })

        alerts = [
            p for p in top_pairs
            if p["error_rate"] > self.thresholds["confusion_alert"]
        ]

        return {
            "findings": {
                "confusion_matrix_raw": cm_raw.tolist(),
                "confusion_matrix_normalized": np.round(cm_norm, 4).tolist(),
                "class_order": class_names,
                "top_10_confused_pairs": top_pairs,
                "max_off_diagonal_rate": round(float(max_off_diag), 4),
                "violations_above_15pct": violations,
                "alerts_above_10pct": alerts,
            },
            "pass": len(violations) == 0,
            "details": (
                f"Max off-diagonal error rate: {max_off_diag:.2%}. "
                f"Violations (>15%): {len(violations)}. "
                f"Alerts (>10%): {len(alerts)}. "
                f"Top confused pair: {top_pairs[0]['true_class']} -> "
                f"{top_pairs[0]['predicted_class']} ({top_pairs[0]['error_rate']:.2%})."
            ),
        }
