"""
T-09  Temporal Stability Test (Out-of-Time Validation)
========================================================
If a date column is available, splits by time and compares performance
to the random split.  Also checks for class proportion drift.
"""
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

from tests.base import BaseTest
from common.data_loader import DataLoader
from common.metrics import MetricsCalculator


class TestT09(BaseTest):
    test_id = "T-09"
    test_name = "Temporal Stability (Out-of-Time)"
    test_type = "quantitative"

    def run(self) -> dict:
        loader = DataLoader(self.cfg)
        mc = MetricsCalculator()

        df = loader.load_raw_dataframe()
        date_col = self.cfg["data"].get("date_col")
        icol = self.cfg["data"]["input_col"]
        tcol = self.cfg["data"]["target_col"]

        # Attempt temporal split
        if date_col and date_col in df.columns:
            df["_date"] = pd.to_datetime(df[date_col], errors="coerce")
            df = df.dropna(subset=["_date"]).sort_values("_date").reset_index(drop=True)

            # Train: first 75%, test: last 25%
            cutoff_idx = int(len(df) * 0.75)
            cutoff_date = df["_date"].iloc[cutoff_idx]
            train_df = df.iloc[:cutoff_idx]
            test_df = df.iloc[cutoff_idx:]

            test_texts = test_df[icol].values
            test_labels = loader.encode_labels(test_df[tcol])

            # Predict
            pred_labels, _ = loader.predict_distilbert(test_texts)
            f1_temporal = float(
                f1_score(test_labels, pred_labels, average="macro", zero_division=0)
            )
            report_temporal = mc.full_report(
                test_labels, pred_labels, loader.class_names
            )

            # Random split for comparison
            split = loader.three_way_split()
            pred_rand, _ = loader.predict_distilbert(split["test_texts"])
            f1_random = float(
                f1_score(split["test_labels"], pred_rand, average="macro", zero_division=0)
            )

            f1_gap = abs(f1_random - f1_temporal)

            # Class proportion drift
            train_dist = train_df[tcol].value_counts(normalize=True).to_dict()
            test_dist = test_df[tcol].value_counts(normalize=True).to_dict()
            drift = {}
            for cls in loader.class_names:
                d_train = train_dist.get(cls, 0)
                d_test = test_dist.get(cls, 0)
                drift[cls] = {
                    "train_pct": round(d_train * 100, 2),
                    "test_pct": round(d_test * 100, 2),
                    "drift_pp": round((d_test - d_train) * 100, 2),
                }

            max_drift = max(abs(d["drift_pp"]) for d in drift.values())

            passed = f1_gap <= self.thresholds["temporal_f1_gap_max_pp"] / 100

            return {
                "findings": {
                    "temporal_split_available": True,
                    "cutoff_date": str(cutoff_date),
                    "train_size": len(train_df),
                    "test_size": len(test_df),
                    "f1_temporal_split": round(f1_temporal, 4),
                    "f1_random_split": round(f1_random, 4),
                    "f1_gap": round(f1_gap, 4),
                    "temporal_per_class": report_temporal["per_class"],
                    "class_proportion_drift": drift,
                    "max_class_drift_pp": round(max_drift, 2),
                },
                "pass": passed,
                "details": (
                    f"Temporal F1: {f1_temporal:.4f}, Random F1: {f1_random:.4f}, "
                    f"Gap: {f1_gap:.4f} (threshold: {self.thresholds['temporal_f1_gap_max_pp']}pp). "
                    f"Max class drift: {max_drift:.1f}pp. Pass: {passed}."
                ),
            }
        else:
            return {
                "findings": {
                    "temporal_split_available": False,
                    "reason": f"Date column '{date_col}' not found in dataset. "
                              f"Available columns: {list(df.columns)}",
                },
                "pass": None,
                "details": (
                    f"Cannot perform temporal test: date column '{date_col}' "
                    "not available. Test skipped."
                ),
            }
