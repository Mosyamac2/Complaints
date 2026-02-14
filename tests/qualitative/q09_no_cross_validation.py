"""
Q-09  No Cross-Validation Used; Single Split Results Are Unstable
==================================================================
Searches all source files for any cross-validation usage and reports
the effective test-set sizes from the pipeline.
"""
from tests.base import BaseTest
from common.source_inspector import SourceInspector


class TestQ09(BaseTest):
    test_id = "Q-09"
    test_name = "No Cross-Validation"
    test_type = "qualitative"

    def run(self) -> dict:
        inspector = SourceInspector(self.cfg["paths"]["model_source_dir"])
        cv_info = inspector.check_cross_validation()

        # Read the distilbert results to get test-set size
        import csv, os

        results_path = os.path.join(
            self.cfg["paths"]["model_source_dir"],
            "distilbert-base-uncased-results.csv",
        )
        test_size_from_results = None
        per_class_support = {}
        if os.path.exists(results_path):
            with open(results_path, "r") as f:
                reader = csv.DictReader(f)
                for row in reader:
                    cls = row.get("class", "")
                    support = row.get("support", "")
                    if cls and support:
                        try:
                            per_class_support[cls] = int(float(support))
                        except ValueError:
                            pass
            test_size_from_results = sum(per_class_support.values())

        min_class_support = (
            min(per_class_support.values()) if per_class_support else None
        )

        return {
            "findings": {
                "any_cross_validation_found": cv_info["any_cv_found"],
                "cv_per_file": cv_info["per_file"],
                "test_set_total_size": test_size_from_results,
                "test_set_per_class_support": per_class_support,
                "smallest_class_test_count": min_class_support,
            },
            "pass": cv_info["any_cv_found"],
            "details": (
                f"Cross-validation found: {cv_info['any_cv_found']}. "
                f"Test set size: {test_size_from_results}. "
                f"Smallest class in test set: {min_class_support} samples. "
                "HIGH: All models evaluated on a single random split. "
                f"With only {min_class_support} samples in the smallest class, "
                "one misclassification shifts recall significantly. "
                "Recommendation: implement stratified k-fold CV (k=5 or 10)."
            ),
        }
