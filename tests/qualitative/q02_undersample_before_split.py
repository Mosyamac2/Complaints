"""
Q-02  Undersampling Applied Before Train/Test Split
====================================================
Verifies the order of operations in the main pipeline block and
confirms that class-rebalancing occurs before the data split.
"""
from tests.base import BaseTest
from common.source_inspector import SourceInspector


class TestQ02(BaseTest):
    test_id = "Q-02"
    test_name = "Undersampling Before Split"
    test_type = "qualitative"

    def run(self) -> dict:
        inspector = SourceInspector(self.cfg["paths"]["model_source_dir"])
        order_info = inspector.check_main_operation_order()

        findings = {
            "main_block_operation_order": order_info["operation_order"],
            "undersampling_before_split": order_info["undersampling_before_split"],
        }

        is_problematic = order_info["undersampling_before_split"]

        return {
            "findings": findings,
            "pass": not is_problematic,
            "details": (
                f"Pipeline operation order: {' -> '.join(order_info['operation_order'])}. "
                f"Undersampling before split: {is_problematic}. "
                + (
                    "CRITICAL: The test set class distribution is artificially altered "
                    "and does not represent production (56% credit_reporting). All reported "
                    "metrics are biased. Recommendation: apply rebalancing ONLY to the "
                    "training fold after splitting."
                    if is_problematic
                    else "OK: rebalancing happens after the split."
                )
            ),
        }
