"""
Q-12  No Temporal Validation Despite Temporally Ordered Source Data
====================================================================
Checks whether any date-based splitting is used and whether a date
column is available in the raw data.
"""
import pandas as pd
from tests.base import BaseTest
from common.source_inspector import SourceInspector
from common.data_loader import DataLoader


class TestQ12(BaseTest):
    test_id = "Q-12"
    test_name = "No Temporal Validation"
    test_type = "qualitative"

    def run(self) -> dict:
        inspector = SourceInspector(self.cfg["paths"]["model_source_dir"])
        info = inspector.check_temporal_validation()

        # Check if the raw data has a date column
        loader = DataLoader(self.cfg)
        df = loader.load_raw_dataframe()
        date_col = self.cfg["data"].get("date_col")

        date_col_exists = date_col in df.columns if date_col else False
        date_range = None
        if date_col_exists:
            try:
                dates = pd.to_datetime(df[date_col], errors="coerce")
                date_range = {
                    "min": str(dates.min()),
                    "max": str(dates.max()),
                    "span_days": int((dates.max() - dates.min()).days),
                }
            except Exception:
                pass

        # Check for any date-like columns
        potential_date_cols = [
            c for c in df.columns if "date" in c.lower() or "time" in c.lower()
        ]

        return {
            "findings": {
                "temporal_patterns_in_source": info["temporal_patterns_found"],
                "has_temporal_split_in_code": info["has_temporal_split"],
                "date_column_configured": date_col,
                "date_column_exists_in_data": date_col_exists,
                "date_range": date_range,
                "potential_date_columns": potential_date_cols,
            },
            "pass": info["has_temporal_split"],
            "details": (
                f"Temporal split in source: {info['has_temporal_split']}. "
                f"Date column '{date_col}' exists: {date_col_exists}. "
                + (
                    f"Date range: {date_range['min']} to {date_range['max']} "
                    f"({date_range['span_days']} days). "
                    if date_range
                    else ""
                )
                + "MEDIUM: Random splitting ignores temporal ordering. "
                "Consumer complaint language shifts over time (e.g., COVID-era). "
                "Recommendation: implement a temporal train/test split."
            ),
        }
