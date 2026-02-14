"""
T-11  Borderline / Near-Miss Misclassification Drill-Down
============================================================
Analyses misclassified samples: confidence gaps, near-misses where
the correct class was the runner-up, and common patterns.
"""
import numpy as np
from collections import Counter
from tests.base import BaseTest
from common.data_loader import DataLoader


class TestT11(BaseTest):
    test_id = "T-11"
    test_name = "Borderline Misclassification Drill-Down"
    test_type = "quantitative"

    def run(self) -> dict:
        loader = DataLoader(self.cfg)

        split = loader.three_way_split()
        test_texts = split["test_texts"]
        test_labels = split["test_labels"]

        pred_labels, pred_probs = loader.predict_distilbert(test_texts)
        n = len(test_labels)

        # Identify correct vs incorrect
        correct_mask = pred_labels == test_labels
        incorrect_mask = ~correct_mask
        n_incorrect = int(incorrect_mask.sum())

        # Confidence and top-2 gap
        confidences = np.max(pred_probs, axis=1)
        sorted_probs = np.sort(pred_probs, axis=1)[:, ::-1]
        top2_gap = sorted_probs[:, 0] - sorted_probs[:, 1]

        # Stats for correct vs incorrect
        avg_conf_correct = (
            float(confidences[correct_mask].mean()) if correct_mask.sum() > 0 else None
        )
        avg_conf_incorrect = (
            float(confidences[incorrect_mask].mean()) if n_incorrect > 0 else None
        )
        avg_gap_correct = (
            float(top2_gap[correct_mask].mean()) if correct_mask.sum() > 0 else None
        )
        avg_gap_incorrect = (
            float(top2_gap[incorrect_mask].mean()) if n_incorrect > 0 else None
        )

        # Near-misses: correct class was the #2 prediction
        runner_up = np.argsort(pred_probs, axis=1)[:, -2]
        near_miss_mask = incorrect_mask & (runner_up == test_labels)
        # Alternative: check if true class was #2
        true_class_rank = np.array([
            np.where(np.argsort(pred_probs[i])[::-1] == test_labels[i])[0][0]
            for i in range(n)
        ])
        near_miss_mask2 = incorrect_mask & (true_class_rank == 1)
        n_near_miss = int(near_miss_mask2.sum())
        near_miss_pct = round(100.0 * n_near_miss / max(n_incorrect, 1), 2)

        # Confusion pair analysis for misclassified
        confusion_pairs = Counter()
        for i in np.where(incorrect_mask)[0]:
            pair = (
                loader.inv_label_map[int(test_labels[i])],
                loader.inv_label_map[int(pred_labels[i])],
            )
            confusion_pairs[pair] += 1

        top_confusion_pairs = [
            {"true": k[0], "predicted": k[1], "count": v}
            for k, v in confusion_pairs.most_common(10)
        ]

        # Length of misclassified vs correctly classified
        word_counts = np.array([len(t.split()) for t in test_texts])
        avg_len_correct = (
            float(word_counts[correct_mask].mean()) if correct_mask.sum() > 0 else None
        )
        avg_len_incorrect = (
            float(word_counts[incorrect_mask].mean()) if n_incorrect > 0 else None
        )

        # Sample misclassified for qualitative review
        misclassified_samples = []
        mis_idx = np.where(incorrect_mask)[0]
        rng = np.random.RandomState(42)
        sample_idx = rng.choice(mis_idx, size=min(20, len(mis_idx)), replace=False)
        for idx in sample_idx:
            top3_classes = np.argsort(pred_probs[idx])[::-1][:3]
            misclassified_samples.append({
                "text_preview": str(test_texts[idx])[:200],
                "true_class": loader.inv_label_map[int(test_labels[idx])],
                "predicted_class": loader.inv_label_map[int(pred_labels[idx])],
                "confidence": round(float(confidences[idx]), 4),
                "top2_gap": round(float(top2_gap[idx]), 4),
                "is_near_miss": bool(near_miss_mask2[idx]),
                "top3_probs": {
                    loader.inv_label_map[int(c)]: round(float(pred_probs[idx][c]), 4)
                    for c in top3_classes
                },
            })

        return {
            "findings": {
                "total_test": n,
                "n_incorrect": n_incorrect,
                "error_rate": round(n_incorrect / n, 4),
                "avg_confidence_correct": round(avg_conf_correct, 4) if avg_conf_correct else None,
                "avg_confidence_incorrect": round(avg_conf_incorrect, 4) if avg_conf_incorrect else None,
                "avg_top2_gap_correct": round(avg_gap_correct, 4) if avg_gap_correct else None,
                "avg_top2_gap_incorrect": round(avg_gap_incorrect, 4) if avg_gap_incorrect else None,
                "n_near_misses": n_near_miss,
                "near_miss_pct_of_errors": near_miss_pct,
                "avg_word_length_correct": round(avg_len_correct, 1) if avg_len_correct else None,
                "avg_word_length_incorrect": round(avg_len_incorrect, 1) if avg_len_incorrect else None,
                "top_confusion_pairs": top_confusion_pairs,
                "misclassified_samples": misclassified_samples[:10],
            },
            "pass": None,  # Informational
            "details": (
                f"Misclassified: {n_incorrect}/{n} ({n_incorrect/n:.1%}). "
                f"Near-misses (true class is #2): {n_near_miss} ({near_miss_pct}% of errors). "
                f"Avg confidence gap: correct={avg_gap_correct:.3f}, "
                f"incorrect={avg_gap_incorrect:.3f}. "
                "Informational test; no hard pass/fail threshold."
            ),
        }
