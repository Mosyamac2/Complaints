"""
T-14  Statistical Significance of Performance Differences via Bootstrap
=========================================================================
Bootstraps confidence intervals for all key metrics and performs a
paired test between the primary model and runner-up.
"""
import numpy as np
from sklearn.metrics import f1_score, accuracy_score
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC

from tests.base import BaseTest
from common.data_loader import DataLoader
from common.metrics import MetricsCalculator


class TestT14(BaseTest):
    test_id = "T-14"
    test_name = "Bootstrap Statistical Significance"
    test_type = "quantitative"

    def run(self) -> dict:
        loader = DataLoader(self.cfg)
        mc = MetricsCalculator()
        n_iter = self.cfg["validation"]["bootstrap_iterations"]

        split = loader.three_way_split()
        test_texts = split["test_texts"]
        test_labels = split["test_labels"]
        train_texts = split["train_texts"]
        train_labels = split["train_labels"]

        # Primary model: DistilBERT
        pred_primary, _ = loader.predict_distilbert(test_texts)

        # Runner-up: SVM + TF-IDF (a strong baseline)
        tfidf = TfidfVectorizer(max_features=30000, sublinear_tf=True, min_df=3)
        X_train = tfidf.fit_transform(train_texts)
        X_test = tfidf.transform(test_texts)
        svm = LinearSVC(C=1.0, max_iter=5000, random_state=42)
        svm.fit(X_train, train_labels)
        pred_runner = svm.predict(X_test)

        # Bootstrap CIs for primary model
        def macro_f1(y, p):
            return f1_score(y, p, average="macro", zero_division=0)

        def weighted_f1(y, p):
            return f1_score(y, p, average="weighted", zero_division=0)

        boot_primary_macro = mc.bootstrap_metric(
            test_labels, pred_primary, macro_f1, n_iter=n_iter
        )
        boot_primary_weighted = mc.bootstrap_metric(
            test_labels, pred_primary, weighted_f1, n_iter=n_iter
        )
        boot_primary_acc = mc.bootstrap_metric(
            test_labels, pred_primary, accuracy_score, n_iter=n_iter
        )

        # Per-class F1 CIs
        per_class_boot = {}
        for i, name in enumerate(loader.class_names):
            def class_f1(y, p, cls=i):
                from sklearn.metrics import f1_score as f1s
                # Binary: this class vs rest
                y_bin = (y == cls).astype(int)
                p_bin = (p == cls).astype(int)
                return f1s(y_bin, p_bin, zero_division=0)
            per_class_boot[name] = mc.bootstrap_metric(
                test_labels, pred_primary, class_f1, n_iter=n_iter
            )

        # Bootstrap CIs for runner-up
        boot_runner_macro = mc.bootstrap_metric(
            test_labels, pred_runner, macro_f1, n_iter=n_iter
        )

        # Paired bootstrap test: primary vs runner-up
        paired_test = mc.paired_bootstrap_test(
            test_labels, pred_primary, pred_runner, macro_f1, n_iter=n_iter
        )

        # CI width check
        primary_ci_width = boot_primary_macro["ci_upper"] - boot_primary_macro["ci_lower"]
        ci_width_ok = primary_ci_width <= self.thresholds["bootstrap_ci_width_max_pp"] / 100

        sig = paired_test["p_value"] < self.thresholds["significance_p"]

        return {
            "findings": {
                "primary_model": "DistilBERT",
                "runner_up_model": "LinearSVC + TF-IDF",
                "bootstrap_iterations": n_iter,
                "primary_macro_f1": boot_primary_macro,
                "primary_weighted_f1": boot_primary_weighted,
                "primary_accuracy": boot_primary_acc,
                "primary_per_class_f1": per_class_boot,
                "runner_up_macro_f1": boot_runner_macro,
                "paired_test": {
                    "observed_f1_diff": round(paired_test["observed_diff"], 4),
                    "mean_diff": round(paired_test["mean_diff"], 4),
                    "p_value": round(paired_test["p_value"], 4),
                    "ci_lower": round(paired_test["ci_lower"], 4),
                    "ci_upper": round(paired_test["ci_upper"], 4),
                    "significant_at_005": sig,
                },
                "primary_ci_width_pp": round(primary_ci_width * 100, 2),
            },
            "pass": ci_width_ok and sig,
            "details": (
                f"Primary macro-F1: {boot_primary_macro['mean']:.4f} "
                f"95% CI [{boot_primary_macro['ci_lower']:.4f}, "
                f"{boot_primary_macro['ci_upper']:.4f}] "
                f"(width: {primary_ci_width*100:.2f}pp). "
                f"Runner-up macro-F1: {boot_runner_macro['mean']:.4f}. "
                f"Paired test p-value: {paired_test['p_value']:.4f}. "
                f"Significant: {sig}. CI width OK: {ci_width_ok}."
            ),
        }
