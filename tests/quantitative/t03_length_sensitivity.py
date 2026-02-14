"""
T-03  Narrative Length Sensitivity Analysis
=============================================
Partitions test set by word count and subword token count, computes
per-bucket metrics, and identifies the truncation cliff.
"""
import numpy as np
from sklearn.metrics import f1_score, accuracy_score

from tests.base import BaseTest
from common.data_loader import DataLoader


class TestT03(BaseTest):
    test_id = "T-03"
    test_name = "Narrative Length Sensitivity"
    test_type = "quantitative"

    WORD_BUCKETS = [
        (1, 25), (26, 50), (51, 100), (101, 200),
        (201, 300), (301, 500), (501, 99999),
    ]

    def run(self) -> dict:
        loader = DataLoader(self.cfg)
        split = loader.three_way_split()
        test_texts = split["test_texts"]
        test_labels = split["test_labels"]

        pred_labels, pred_probs = loader.predict_distilbert(test_texts)

        # Word-count buckets
        word_counts = np.array([DataLoader.word_count(t) for t in test_texts])
        overall_f1 = float(f1_score(test_labels, pred_labels, average="macro", zero_division=0))

        word_bucket_results = []
        for lo, hi in self.WORD_BUCKETS:
            mask = (word_counts >= lo) & (word_counts <= hi)
            n = int(mask.sum())
            if n == 0:
                word_bucket_results.append({
                    "bucket": f"{lo}-{hi}", "n": 0,
                    "accuracy": None, "macro_f1": None,
                })
                continue
            acc = float(accuracy_score(test_labels[mask], pred_labels[mask]))
            mf1 = float(f1_score(test_labels[mask], pred_labels[mask], average="macro", zero_division=0))
            word_bucket_results.append({
                "bucket": f"{lo}-{hi}", "n": n,
                "accuracy": round(acc, 4), "macro_f1": round(mf1, 4),
            })

        # Subword-token buckets (for truncation analysis)
        tokenizer = loader.get_distilbert_tokenizer()
        sw_counts = np.array([
            len(tokenizer.encode(t, add_special_tokens=True)) for t in test_texts
        ])
        max_len = self.cfg["model"]["max_len"]

        non_trunc_mask = sw_counts <= max_len
        trunc_mask = sw_counts > max_len

        f1_non_trunc = (
            float(f1_score(test_labels[non_trunc_mask], pred_labels[non_trunc_mask],
                           average="macro", zero_division=0))
            if non_trunc_mask.sum() > 0 else None
        )
        f1_trunc = (
            float(f1_score(test_labels[trunc_mask], pred_labels[trunc_mask],
                           average="macro", zero_division=0))
            if trunc_mask.sum() > 0 else None
        )

        trunc_gap = (
            round(f1_non_trunc - f1_trunc, 4)
            if f1_non_trunc is not None and f1_trunc is not None
            else None
        )

        # Per-bucket for subword tokens
        sw_buckets_def = [
            (1, 64), (65, 128), (129, 150), (151, 256), (257, 512), (513, 99999),
        ]
        sw_bucket_results = []
        for lo, hi in sw_buckets_def:
            mask = (sw_counts >= lo) & (sw_counts <= hi)
            n = int(mask.sum())
            if n == 0:
                sw_bucket_results.append({"bucket": f"{lo}-{hi}", "n": 0, "macro_f1": None})
                continue
            mf1 = float(f1_score(test_labels[mask], pred_labels[mask], average="macro", zero_division=0))
            sw_bucket_results.append({
                "bucket": f"{lo}-{hi}", "n": n, "macro_f1": round(mf1, 4),
            })

        # Threshold check
        max_drop = 0
        for b in word_bucket_results:
            if b["macro_f1"] is not None and b["n"] >= 10:
                drop = overall_f1 - b["macro_f1"]
                max_drop = max(max_drop, drop)

        passed = (
            max_drop <= self.thresholds["length_drop_max_pp"] / 100
            and (trunc_gap is None or trunc_gap <= self.thresholds["truncation_drop_max_pp"] / 100)
        )

        return {
            "findings": {
                "overall_macro_f1": round(overall_f1, 4),
                "word_count_buckets": word_bucket_results,
                "subword_token_buckets": sw_bucket_results,
                "max_len_threshold": max_len,
                "n_non_truncated": int(non_trunc_mask.sum()),
                "n_truncated": int(trunc_mask.sum()),
                "f1_non_truncated": round(f1_non_trunc, 4) if f1_non_trunc else None,
                "f1_truncated": round(f1_trunc, 4) if f1_trunc else None,
                "truncation_f1_gap": trunc_gap,
                "max_word_bucket_drop": round(max_drop, 4),
            },
            "pass": passed,
            "details": (
                f"Overall macro-F1: {overall_f1:.4f}. "
                f"Max drop across word-count buckets: {max_drop:.4f} "
                f"(threshold: {self.thresholds['length_drop_max_pp']}pp). "
                f"Truncation gap (non-trunc vs trunc F1): {trunc_gap}. "
                f"Pass: {passed}."
            ),
        }
