"""
Centralised data loading, splitting, and model loading utilities.
All tests share this module so that splits are consistent.
"""
import os
import pickle
import re
import warnings
from functools import lru_cache
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, StratifiedKFold


class DataLoader:
    """Loads raw data, creates proper splits, and loads trained models."""

    def __init__(self, cfg: dict):
        self.cfg = cfg
        self.paths = cfg["paths"]
        self.data_cfg = cfg["data"]
        self.val_cfg = cfg["validation"]
        self._raw_df: Optional[pd.DataFrame] = None
        self._label_map: Optional[Dict[str, int]] = None
        self._inv_label_map: Optional[Dict[int, str]] = None

    # ------------------------------------------------------------------
    # Raw data
    # ------------------------------------------------------------------
    def load_raw_dataframe(self) -> pd.DataFrame:
        """Load the full complaints CSV, drop NAs on input/target cols."""
        if self._raw_df is None:
            path = self.paths["raw_data"]
            df = pd.read_csv(path)
            icol = self.data_cfg["input_col"]
            tcol = self.data_cfg["target_col"]
            df = df.dropna(subset=[icol, tcol]).reset_index(drop=True)
            self._raw_df = df
        return self._raw_df

    @property
    def label_map(self) -> Dict[str, int]:
        if self._label_map is None:
            self._label_map = dict(self.data_cfg["label_map"])
        return self._label_map

    @property
    def inv_label_map(self) -> Dict[int, str]:
        if self._inv_label_map is None:
            self._inv_label_map = {v: k for k, v in self.label_map.items()}
        return self._inv_label_map

    @property
    def class_names(self) -> List[str]:
        return [self.inv_label_map[i] for i in range(len(self.label_map))]

    def encode_labels(self, series: pd.Series) -> np.ndarray:
        """Encode string labels using the canonical fixed label map."""
        return series.map(self.label_map).values

    # ------------------------------------------------------------------
    # Proper 3-way split (train / val / test)
    # ------------------------------------------------------------------
    def three_way_split(
        self,
        texts: np.ndarray = None,
        labels: np.ndarray = None,
        val_size: float = None,
        test_size: float = None,
        seed: int = None,
    ) -> dict:
        """
        Stratified 3-way split on the *full* dataset (no subsampling,
        no pre-split undersampling).  Returns dict with keys:
        train_texts, val_texts, test_texts,
        train_labels, val_labels, test_labels
        """
        if texts is None or labels is None:
            df = self.load_raw_dataframe()
            texts = df[self.data_cfg["input_col"]].values
            labels = self.encode_labels(df[self.data_cfg["target_col"]])

        val_size = val_size or self.val_cfg["val_size"]
        test_size = test_size or self.val_cfg["test_size"]
        seed = seed or self.val_cfg["random_seed"]

        # First split: train+val vs test
        train_val_texts, test_texts, train_val_labels, test_labels = train_test_split(
            texts, labels, test_size=test_size, stratify=labels, random_state=seed
        )
        # Second split: train vs val
        relative_val = val_size / (1 - test_size)
        train_texts, val_texts, train_labels, val_labels = train_test_split(
            train_val_texts, train_val_labels,
            test_size=relative_val, stratify=train_val_labels, random_state=seed
        )
        return {
            "train_texts": train_texts,
            "val_texts": val_texts,
            "test_texts": test_texts,
            "train_labels": train_labels,
            "val_labels": val_labels,
            "test_labels": test_labels,
        }

    def get_cv_folds(
        self, texts: np.ndarray, labels: np.ndarray, n_folds: int = None, seed: int = None
    ):
        """Yield (train_idx, val_idx) for stratified k-fold."""
        n_folds = n_folds or self.val_cfg["n_cv_folds"]
        seed = seed or self.val_cfg["random_seed"]
        skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
        yield from skf.split(texts, labels)

    # ------------------------------------------------------------------
    # Load original pipeline artefacts (for audit / comparison)
    # ------------------------------------------------------------------
    def load_original_split(self) -> dict:
        """Load the train/test pickles produced by the original pipeline."""
        data = {}
        for key in ("train_x", "test_x", "train_y", "test_y", "label_map"):
            path = self.paths.get(f"{key}_pkl")
            if path and os.path.exists(path):
                with open(path, "rb") as f:
                    data[key] = pickle.load(f)
            else:
                data[key] = None
        return data

    # ------------------------------------------------------------------
    # Model loading
    # ------------------------------------------------------------------
    def load_distilbert_model(self):
        """Load the trained DistilBERT Keras model."""
        import tensorflow as tf
        from transformers import TFDistilBertForSequenceClassification

        path = self.paths["distilbert_model"]
        custom_objects = {
            "TFDistilBertForSequenceClassification": TFDistilBertForSequenceClassification
        }
        model = tf.keras.models.load_model(path, custom_objects=custom_objects)
        return model

    def get_distilbert_tokenizer(self):
        """Return the HuggingFace tokenizer matching the model."""
        from transformers import AutoTokenizer

        name = self.cfg["model"]["transformer_name"]
        return AutoTokenizer.from_pretrained(name)

    def tokenize_for_distilbert(
        self, texts, max_len: int = None
    ) -> dict:
        """Tokenize raw texts for DistilBERT prediction."""
        import tensorflow as tf

        tokenizer = self.get_distilbert_tokenizer()
        max_len = max_len or self.cfg["model"]["max_len"]

        # Ensure plain strings
        if isinstance(texts, np.ndarray):
            texts = texts.tolist()
        if isinstance(texts[0], list):
            texts = [" ".join(t) for t in texts]

        enc = tokenizer(
            texts,
            add_special_tokens=True,
            max_length=max_len,
            padding="max_length",
            truncation=True,
            return_attention_mask=True,
            return_tensors="tf",
        )
        return enc

    def predict_distilbert(self, texts, max_len: int = None, batch_size: int = None):
        """
        Run DistilBERT inference.  Returns (pred_labels, pred_probs).
        pred_probs shape: (n_samples, n_classes)
        """
        model = self.load_distilbert_model()
        enc = self.tokenize_for_distilbert(texts, max_len)
        batch_size = batch_size or self.cfg["model"]["batch_size"]

        probs = model.predict(
            {"input_ids": enc["input_ids"], "attention_mask": enc["attention_mask"]},
            batch_size=batch_size,
            verbose=0,
        )
        pred_labels = np.argmax(probs, axis=1)
        return pred_labels, probs

    # ------------------------------------------------------------------
    # Undersampling helper (mirrors original but can be applied post-split)
    # ------------------------------------------------------------------
    @staticmethod
    def undersample(texts, labels, target_class: int, factor: int, seed: int = 42):
        """Undersample a single class by `factor` after split."""
        rng = np.random.RandomState(seed)
        mask_target = labels == target_class
        idx_target = np.where(mask_target)[0]
        idx_other = np.where(~mask_target)[0]
        n_keep = int(np.ceil(len(idx_target) / factor))
        idx_keep = rng.choice(idx_target, size=n_keep, replace=False)
        idx_all = np.concatenate([idx_keep, idx_other])
        rng.shuffle(idx_all)
        return texts[idx_all], labels[idx_all]

    # ------------------------------------------------------------------
    # Text utilities
    # ------------------------------------------------------------------
    @staticmethod
    def word_count(text: str) -> int:
        return len(text.split())

    @staticmethod
    def subword_token_count(text: str, tokenizer) -> int:
        return len(tokenizer.encode(text, add_special_tokens=True))

    @staticmethod
    def simple_tokenize(text: str) -> list:
        """Mirror the original tokenizer in processing.py."""
        text = re.sub(r"(x{2,})", "", text)
        tokens = re.findall(r"['\w]+", text)
        return [t for t in tokens if len(t) > 2]
