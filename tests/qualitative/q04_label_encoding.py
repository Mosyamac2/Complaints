"""
Q-04  Label Encoding Via .cat.codes Is Non-Deterministic
=========================================================
Verifies whether the label mapping is fixed or derived dynamically
from the sampled data subset via pandas .cat.codes.
"""
import numpy as np
import pandas as pd

from tests.base import BaseTest
from common.source_inspector import SourceInspector
from common.data_loader import DataLoader


class TestQ04(BaseTest):
    test_id = "Q-04"
    test_name = "Non-Deterministic Label Encoding"
    test_type = "qualitative"

    def run(self) -> dict:
        inspector = SourceInspector(self.cfg["paths"]["model_source_dir"])
        info = inspector.check_label_encoding()

        # Empirical check: run .cat.codes on differently-sampled subsets
        loader = DataLoader(self.cfg)
        df = loader.load_raw_dataframe()
        tcol = self.cfg["data"]["target_col"]
        labels_col = df[tcol]

        # Simulate 5 random subsamples and check if mapping is stable
        maps = []
        for seed in range(5):
            subset = labels_col.sample(frac=0.1, random_state=seed)
            codes = subset.astype("category").cat.codes
            mapping = {
                label: int(code)
                for label, code in zip(subset, codes)
            }
            # Deduplicate
            mapping = dict(sorted(set(mapping.items()), key=lambda x: x[1]))
            maps.append(mapping)

        all_identical = all(m == maps[0] for m in maps)

        return {
            "findings": {
                "uses_cat_codes": info["uses_cat_codes"],
                "has_explicit_fixed_map": info["has_explicit_fixed_map"],
                "empirical_maps_identical_across_5_seeds": all_identical,
                "sample_mappings": maps[:3],
            },
            "pass": not info["uses_cat_codes"] or all_identical,
            "details": (
                f"Uses .cat.codes: {info['uses_cat_codes']}. "
                f"Maps identical across seeds: {all_identical}. "
                + (
                    "Note: .cat.codes uses lexicographic order, so for this dataset "
                    "the mapping is likely stable. However, it is not guaranteed across "
                    "pandas versions or if label strings change. "
                    "Recommendation: replace with an explicit fixed dictionary."
                    if info["uses_cat_codes"]
                    else "OK: uses a fixed mapping."
                )
            ),
        }
