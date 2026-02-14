"""
Q-03  No Stratification in Train/Test Split
============================================
Checks whether the train_test_split call uses the stratify parameter.
"""
from tests.base import BaseTest
from common.source_inspector import SourceInspector


class TestQ03(BaseTest):
    test_id = "Q-03"
    test_name = "No Stratification in Split"
    test_type = "qualitative"

    def run(self) -> dict:
        inspector = SourceInspector(self.cfg["paths"]["model_source_dir"])
        info = inspector.check_stratification()

        return {
            "findings": {
                "stratify_parameter_present": info["has_stratify"],
                "split_data_source": info["function_source"],
            },
            "pass": info["has_stratify"],
            "details": (
                "stratify parameter "
                + ("IS" if info["has_stratify"] else "IS NOT")
                + " used in train_test_split. "
                + (
                    ""
                    if info["has_stratify"]
                    else "HIGH: With small sample sizes and 5 unequal classes, non-stratified "
                    "splitting can produce test folds with very few minority-class samples. "
                    "Recommendation: add stratify=train_y to train_test_split."
                )
            ),
        }
