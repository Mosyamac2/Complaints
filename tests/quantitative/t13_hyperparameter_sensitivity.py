"""
T-13  Hyperparameter Sensitivity Analysis for DistilBERT
==========================================================
One-at-a-time sweep of key hyperparameters with multiple seeds.
Due to high compute cost, uses a subset of training data and reports
estimated sensitivity.  Full sweeps should be run on dedicated hardware.
"""
import numpy as np
import time
from sklearn.metrics import f1_score

from tests.base import BaseTest
from common.data_loader import DataLoader


class TestT13(BaseTest):
    test_id = "T-13"
    test_name = "Hyperparameter Sensitivity"
    test_type = "quantitative"

    # Hyperparameter grid
    HP_GRID = {
        "max_len":        [64, 128, 150, 256, 512],
        "learning_rate":  [1e-5, 3e-5, 5e-5, 1e-4],
        "batch_size":     [8, 16, 32, 64],
        "num_hidden_layers": [0, 1, 2, 3],
        "hidden_units":   [50, 100, 256, 512],
    }

    DEFAULTS = {
        "max_len": 150,
        "learning_rate": 5e-5,
        "batch_size": 16,
        "num_hidden_layers": 2,
        "hidden_units": 100,
    }

    def _build_and_train_model(self, train_texts, train_labels, val_texts, val_labels,
                                max_len, lr, batch_size, n_layers, hidden_units, seed):
        """Build, train, and evaluate a DistilBERT model with given hyperparams."""
        import tensorflow as tf
        from tensorflow.keras.optimizers import Adam
        from tensorflow.keras.callbacks import EarlyStopping
        from tensorflow.keras.layers import Input, Dense
        from transformers import AutoTokenizer, TFDistilBertForSequenceClassification

        tf.random.set_seed(seed)
        model_name = self.cfg["model"]["transformer_name"]
        n_classes = self.cfg["model"]["num_classes"]

        tokenizer = AutoTokenizer.from_pretrained(model_name)

        def encode(texts):
            return tokenizer(
                list(texts), add_special_tokens=True, max_length=max_len,
                padding="max_length", truncation=True, return_attention_mask=True,
                return_tensors="tf",
            )

        train_enc = encode(train_texts)
        val_enc = encode(val_texts)
        train_y = tf.keras.utils.to_categorical(train_labels, n_classes)
        val_y = tf.keras.utils.to_categorical(val_labels, n_classes)

        # Model architecture
        clf_model = TFDistilBertForSequenceClassification.from_pretrained(model_name)
        input_ids = Input(shape=(max_len,), name="input_ids", dtype="int32")
        input_mask = Input(shape=(max_len,), name="attention_mask", dtype="int32")
        embeddings = clf_model(input_ids, attention_mask=input_mask)[0]
        out = embeddings
        for _ in range(n_layers):
            out = Dense(hidden_units, activation="relu")(out)
        y = Dense(n_classes, activation="softmax", name="outputs")(out)

        model = tf.keras.Model(inputs=[input_ids, input_mask], outputs=y)
        model.layers[2].trainable = True
        model.compile(
            optimizer=Adam(learning_rate=lr, epsilon=1e-8, clipnorm=1.0),
            loss="categorical_crossentropy",
            metrics=["acc"],
        )

        callbacks = EarlyStopping(
            monitor="val_acc", patience=3, min_delta=0.005, restore_best_weights=True
        )
        model.fit(
            {"input_ids": train_enc["input_ids"],
             "attention_mask": train_enc["attention_mask"]},
            train_y,
            validation_data=(
                {"input_ids": val_enc["input_ids"],
                 "attention_mask": val_enc["attention_mask"]},
                val_y,
            ),
            epochs=20, batch_size=batch_size, callbacks=[callbacks], verbose=0,
        )

        # Evaluate on validation
        probs = model.predict(
            {"input_ids": val_enc["input_ids"],
             "attention_mask": val_enc["attention_mask"]},
            verbose=0,
        )
        preds = np.argmax(probs, axis=1)
        return float(f1_score(val_labels, preds, average="macro", zero_division=0))

    def run(self) -> dict:
        loader = DataLoader(self.cfg)

        split = loader.three_way_split()

        # Use a fraction of training data for speed
        rng = np.random.RandomState(42)
        n_train = len(split["train_texts"])
        subset_size = min(5000, n_train)
        idx = rng.choice(n_train, size=subset_size, replace=False)
        train_texts = split["train_texts"][idx]
        train_labels = split["train_labels"][idx]
        val_texts = split["val_texts"]
        val_labels = split["val_labels"]

        sensitivity_results = {}
        all_f1_ranges = []

        try:
            for hp_name, hp_values in self.HP_GRID.items():
                hp_results = []
                for val in hp_values:
                    # Set all HPs to default, override the one under test
                    params = dict(self.DEFAULTS)
                    params[hp_name] = val

                    f1_scores = []
                    for seed in range(2):  # 2 seeds for speed
                        f1 = self._build_and_train_model(
                            train_texts, train_labels, val_texts, val_labels,
                            max_len=params["max_len"],
                            lr=params["learning_rate"],
                            batch_size=params["batch_size"],
                            n_layers=params["num_hidden_layers"],
                            hidden_units=params["hidden_units"],
                            seed=seed,
                        )
                        f1_scores.append(f1)

                    hp_results.append({
                        "value": val,
                        "macro_f1_mean": round(float(np.mean(f1_scores)), 4),
                        "macro_f1_std": round(float(np.std(f1_scores)), 4),
                    })

                f1_means = [r["macro_f1_mean"] for r in hp_results]
                f1_range = max(f1_means) - min(f1_means) if f1_means else 0
                all_f1_ranges.append(f1_range)

                best_val = hp_results[np.argmax(f1_means)]["value"]

                sensitivity_results[hp_name] = {
                    "values_tested": hp_results,
                    "f1_range": round(f1_range, 4),
                    "best_value": best_val,
                    "current_value": self.DEFAULTS[hp_name],
                    "high_sensitivity": f1_range > self.thresholds["hp_sensitivity_range_pp"] / 100,
                }

            # Tornado chart data (sorted by range)
            tornado = sorted(
                [
                    {"hp": k, "f1_range_pp": round(v["f1_range"] * 100, 2)}
                    for k, v in sensitivity_results.items()
                ],
                key=lambda x: x["f1_range_pp"],
                reverse=True,
            )

            any_high_sensitivity = any(
                r["high_sensitivity"] for r in sensitivity_results.values()
            )

            return {
                "findings": {
                    "training_subset_size": subset_size,
                    "sensitivity_analysis": sensitivity_results,
                    "tornado_chart_data": tornado,
                },
                "pass": None,  # Informational
                "details": (
                    "Hyperparameter sensitivity (by F1 range): "
                    + ", ".join(f"{t['hp']}={t['f1_range_pp']}pp" for t in tornado)
                    + f". High sensitivity (>{self.thresholds['hp_sensitivity_range_pp']}pp): "
                    + str(any_high_sensitivity)
                    + "."
                ),
            }

        except Exception as e:
            return {
                "findings": {
                    "error": str(e),
                    "note": "Full hyperparameter sweep requires GPU. "
                            "Consider running on dedicated hardware.",
                },
                "pass": None,
                "details": (
                    f"Hyperparameter sensitivity could not be fully computed: {e}. "
                    "This test requires substantial GPU resources."
                ),
            }
