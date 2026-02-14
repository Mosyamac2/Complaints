"""
Q-01  Aggressive Subsampling Reduces Effective Training Data
============================================================
Inspects the SAMPLE_RATE parameter, calculates effective sample counts
through the full pipeline, and compares to total available data.
"""
import math
from tests.base import BaseTest
from common.source_inspector import SourceInspector
from common.data_loader import DataLoader


class TestQ01(BaseTest):
    test_id = "Q-01"
    test_name = "Aggressive Subsampling (7.5%)"
    test_type = "qualitative"

    def run(self) -> dict:
        inspector = SourceInspector(self.cfg["paths"]["model_source_dir"])
        loader = DataLoader(self.cfg)

        # 1. Read SAMPLE_RATE from source
        sr_info = inspector.check_sample_rate()
        sample_rate = sr_info["parsed"] or self.cfg["data"]["original_sample_rate"]

        # 2. Count full dataset size
        df = loader.load_raw_dataframe()
        total_records = len(df)
        icol = self.cfg["data"]["input_col"]
        tcol = self.cfg["data"]["target_col"]

        # 3. Simulate pipeline reductions
        after_sampling = int(total_records * sample_rate)

        # Credit reporting proportion & undersample factor
        cr_col = self.cfg["data"]["original_undersample_class"]
        cr_proportion = (df[tcol] == cr_col).mean()
        factor = self.cfg["data"]["original_undersample_factor"]
        cr_count = int(after_sampling * cr_proportion)
        cr_after = math.ceil(cr_count / factor)
        other_count = after_sampling - cr_count
        after_undersampling = cr_after + other_count

        test_size = self.cfg["data"]["original_test_size"]
        train_count = int(after_undersampling * (1 - test_size))
        test_count = after_undersampling - train_count

        # 4. Per-class counts in the natural distribution
        class_dist = df[tcol].value_counts().to_dict()

        findings = {
            "SAMPLE_RATE_in_source": sr_info["raw_value"],
            "sample_rate": sample_rate,
            "total_records_available": total_records,
            "after_7_5pct_sampling": after_sampling,
            "credit_reporting_proportion": round(cr_proportion, 3),
            "after_undersampling": after_undersampling,
            "estimated_train_size": train_count,
            "estimated_test_size": test_count,
            "data_utilisation_pct": round(100.0 * train_count / total_records, 2),
            "full_class_distribution": class_dist,
        }

        severity = "CRITICAL" if sample_rate < 0.25 else ("HIGH" if sample_rate < 0.5 else "OK")

        return {
            "findings": findings,
            "pass": sample_rate >= 0.5,
            "details": (
                f"SAMPLE_RATE = {sample_rate}. From {total_records:,} total records, "
                f"only ~{train_count:,} reach training ({findings['data_utilisation_pct']}% "
                f"utilisation). Severity: {severity}. "
                f"Recommendation: increase to >= 50% or use full dataset."
            ),
        }
