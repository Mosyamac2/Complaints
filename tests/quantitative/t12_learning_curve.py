"""
T-12  Sample Size Sensitivity (Learning Curve) Analysis
=========================================================
Trains the model on increasing fractions of training data and plots
the learning curve to determine if the model is data-starved.
"""
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.metrics import f1_score

from tests.base import BaseTest
from common.data_loader import DataLoader


class TestT12(BaseTest):
    test_id = "T-12"
    test_name = "Learning Curve / Sample Size"
    test_type = "quantitative"

    FRACTIONS = [0.10, 0.25, 0.50, 0.75, 1.00]

    def run(self) -> dict:
        loader = DataLoader(self.cfg)

        split = loader.three_way_split()
        train_texts = split["train_texts"]
        train_labels = split["train_labels"]
        test_texts = split["test_texts"]
        test_labels = split["test_labels"]

        # Use SVM+TF-IDF as a fast proxy (training DistilBERT 5x is very
        # expensive; the learning-curve shape is comparable for the purpose
        # of detecting data starvation).
        tfidf = TfidfVectorizer(max_features=30000, sublinear_tf=True, min_df=3)
        X_train_full = tfidf.fit_transform(train_texts)
        X_test = tfidf.transform(test_texts)

        rng = np.random.RandomState(42)
        n_train = X_train_full.shape[0]

        curve = []
        for frac in self.FRACTIONS:
            n_subset = max(int(n_train * frac), 100)
            idx = rng.choice(n_train, size=n_subset, replace=False)
            X_sub = X_train_full[idx]
            y_sub = train_labels[idx]

            # Bootstrap: train 3 times with different subsets
            f1_scores = []
            for seed in range(3):
                rng_inner = np.random.RandomState(seed + 100)
                idx_inner = rng_inner.choice(n_train, size=n_subset, replace=False)
                X_s = X_train_full[idx_inner]
                y_s = train_labels[idx_inner]
                clf = LinearSVC(C=1.0, max_iter=5000, random_state=seed)
                clf.fit(X_s, y_s)
                pred = clf.predict(X_test)
                f1_scores.append(
                    float(f1_score(test_labels, pred, average="macro", zero_division=0))
                )

            curve.append({
                "fraction": frac,
                "n_samples": n_subset,
                "macro_f1_mean": round(float(np.mean(f1_scores)), 4),
                "macro_f1_std": round(float(np.std(f1_scores)), 4),
            })

        # Check: improvement from 75% -> 100%
        f1_at_75 = next(c["macro_f1_mean"] for c in curve if c["fraction"] == 0.75)
        f1_at_100 = next(c["macro_f1_mean"] for c in curve if c["fraction"] == 1.00)
        improvement_75_to_100 = f1_at_100 - f1_at_75

        data_starved = improvement_75_to_100 > self.thresholds["learning_curve_gap_pp"] / 100

        # Also check 50% -> 100% for a broader view
        f1_at_50 = next(c["macro_f1_mean"] for c in curve if c["fraction"] == 0.50)
        improvement_50_to_100 = f1_at_100 - f1_at_50

        return {
            "findings": {
                "proxy_model": "LinearSVC + TF-IDF (fast proxy for learning curve shape)",
                "learning_curve": curve,
                "f1_at_50pct": round(f1_at_50, 4),
                "f1_at_75pct": round(f1_at_75, 4),
                "f1_at_100pct": round(f1_at_100, 4),
                "improvement_75_to_100_pp": round(improvement_75_to_100 * 100, 2),
                "improvement_50_to_100_pp": round(improvement_50_to_100 * 100, 2),
                "data_starved": data_starved,
            },
            "pass": not data_starved,
            "details": (
                f"Learning curve (SVM proxy): F1 at 50%={f1_at_50:.4f}, "
                f"75%={f1_at_75:.4f}, 100%={f1_at_100:.4f}. "
                f"Improvement 75%->100%: {improvement_75_to_100*100:.2f}pp "
                f"(threshold: {self.thresholds['learning_curve_gap_pp']}pp). "
                f"Data-starved: {data_starved}. "
                + (
                    "Model would likely benefit from more training data."
                    if data_starved
                    else "Learning curve is plateauing; current data volume may be sufficient."
                )
            ),
        }
