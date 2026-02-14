"""
Q-10  Test Set Used for Early Stopping (Data Leakage)
======================================================
Confirms that the DistilBERT model uses the test set as
validation_data for EarlyStopping, then evaluates on the same set.
"""
from tests.base import BaseTest
from common.source_inspector import SourceInspector


class TestQ10(BaseTest):
    test_id = "Q-10"
    test_name = "Test Set Used for Early Stopping"
    test_type = "qualitative"

    def run(self) -> dict:
        inspector = SourceInspector(self.cfg["paths"]["model_source_dir"])
        info = inspector.check_test_as_validation()

        # Also check LSTM path
        lstm_src = inspector.function_source("model_funcs.py", "lstm_train") or ""
        lstm_uses_val_split = "validation_split" in lstm_src

        # Check EarlyStopping monitor
        distilbert_src = inspector._read("_distilbert.py")
        monitors_val_acc = "monitor='val_acc'" in distilbert_src or 'monitor="val_acc"' in distilbert_src

        return {
            "findings": {
                "bert_train_receives_test_as_validation": info[
                    "bert_train_uses_test_as_val"
                ],
                "main_passes_test_data_to_bert_train": info[
                    "main_passes_test_data"
                ],
                "early_stopping_monitors_val_acc": monitors_val_acc,
                "lstm_uses_validation_split_from_train": lstm_uses_val_split,
                "bert_train_source": info["bert_train_source"],
            },
            "pass": not info["bert_train_uses_test_as_val"],
            "details": (
                "CRITICAL: bert_train uses test_data as validation_data: "
                f"{info['bert_train_uses_test_as_val']}. "
                f"EarlyStopping monitors val_acc: {monitors_val_acc}. "
                "The model selects its best epoch based on test-set performance, "
                "then reports metrics on the same test set. This is information "
                "leakage — the reported 83% accuracy is an upper-bound estimate. "
                "Note: LSTM uses validation_split=0.1 from training data, which "
                "is correct but inconsistent with the BERT approach. "
                "Recommendation: implement a proper 3-way split (train/val/test)."
            ),
        }
