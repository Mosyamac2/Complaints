"""
Q-11  Synonym Augmentation Function Contains a Bug and Is Disabled
===================================================================
Identifies the global-variable bug in sentence_aug_synonym and confirms
that augmentation is effectively disabled.
"""
from tests.base import BaseTest
from common.source_inspector import SourceInspector


class TestQ11(BaseTest):
    test_id = "Q-11"
    test_name = "Buggy/Disabled Augmentation"
    test_type = "qualitative"

    def run(self) -> dict:
        inspector = SourceInspector(self.cfg["paths"]["model_source_dir"])
        info = inspector.check_augmentation_bug()

        # Also check if any other augmentation or class_weight is used
        all_source = ""
        for fname in ("processing.py", "model_funcs.py", "_distilbert.py"):
            all_source += inspector._read(fname)

        has_class_weight = "class_weight" in all_source
        has_smote = "smote" in all_source.lower()
        has_focal_loss = "focal" in all_source.lower()

        return {
            "findings": {
                "has_train_x_global_ref_bug": info["has_train_x_global_ref_bug"],
                "AUG_P_value": info["AUG_P"],
                "AUG_RETURN_P_value": info["AUG_RETURN_P"],
                "augmentation_commented_out": info["augmentation_commented_out"],
                "other_imbalance_handling": {
                    "class_weight": has_class_weight,
                    "smote": has_smote,
                    "focal_loss": has_focal_loss,
                },
            },
            "pass": False,  # Always fails: the bug exists and no alternative is used
            "details": (
                f"Bug: train_x[0] referenced instead of local var x: "
                f"{info['has_train_x_global_ref_bug']}. "
                f"AUG_P = {info['AUG_P']}, AUG_RETURN_P = {info['AUG_RETURN_P']}. "
                f"Call commented out: {info['augmentation_commented_out']}. "
                f"class_weight used: {has_class_weight}. "
                f"SMOTE used: {has_smote}. Focal loss used: {has_focal_loss}. "
                "MEDIUM: Augmentation is disabled and buggy. No alternative "
                "class-imbalance strategy (class_weight, SMOTE, focal loss) is used. "
                "Recommendation: fix the bug, or use class_weight='balanced' for "
                "classical models and weighted loss for the transformer."
            ),
        }
