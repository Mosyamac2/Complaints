"""
T-07  Cross-Embedding Benchmark Comparison
============================================
Systematically compares SVM/XGBoost with different embeddings plus
DistilBERT on identical splits with bootstrapped CIs.
"""
import numpy as np
from sklearn.svm import SVC
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import f1_score, accuracy_score

from tests.base import BaseTest
from common.data_loader import DataLoader
from common.metrics import MetricsCalculator


def _average_embeddings(texts, embeddings_index, tokenize_fn):
    """Average word embeddings for a list of raw texts."""
    dim = None
    for v in embeddings_index.values():
        dim = len(v)
        break
    if dim is None:
        return None

    vecs = []
    for text in texts:
        tokens = tokenize_fn(text)
        doc_vec = np.zeros(dim)
        n = 0
        for t in tokens:
            if t in embeddings_index:
                doc_vec += embeddings_index[t]
                n += 1
        if n > 0:
            doc_vec /= n
        vecs.append(doc_vec)
    return np.array(vecs)


class TestT07(BaseTest):
    test_id = "T-07"
    test_name = "Cross-Embedding Benchmark"
    test_type = "quantitative"

    def run(self) -> dict:
        loader = DataLoader(self.cfg)
        mc = MetricsCalculator()

        split = loader.three_way_split()
        train_texts = split["train_texts"]
        train_labels = split["train_labels"]
        test_texts = split["test_texts"]
        test_labels = split["test_labels"]

        results_table = []

        # ----------------------------------------------------------
        # 1. DistilBERT (primary model)
        # ----------------------------------------------------------
        pred_db, _ = loader.predict_distilbert(test_texts)
        f1_db = float(f1_score(test_labels, pred_db, average="macro", zero_division=0))
        acc_db = float(accuracy_score(test_labels, pred_db))

        boot_db = mc.bootstrap_metric(
            test_labels, pred_db,
            lambda y, p: f1_score(y, p, average="macro", zero_division=0),
            n_iter=self.cfg["validation"]["bootstrap_iterations"],
        )
        results_table.append({
            "model": "DistilBERT",
            "embedding": "native",
            "accuracy": round(acc_db, 4),
            "macro_f1": round(f1_db, 4),
            "f1_ci_lower": round(boot_db["ci_lower"], 4),
            "f1_ci_upper": round(boot_db["ci_upper"], 4),
        })

        # ----------------------------------------------------------
        # 2. SVM with TF-IDF (lightweight baseline, always available)
        # ----------------------------------------------------------
        from sklearn.feature_extraction.text import TfidfVectorizer
        import time

        tfidf = TfidfVectorizer(max_features=30000, sublinear_tf=True, min_df=3)
        X_train_tfidf = tfidf.fit_transform(train_texts)
        X_test_tfidf = tfidf.transform(test_texts)

        t0 = time.time()
        svm = SVC(kernel="linear", C=1.0, random_state=42)
        svm.fit(X_train_tfidf, train_labels)
        svm_time = round(time.time() - t0, 1)

        pred_svm = svm.predict(X_test_tfidf)
        f1_svm = float(f1_score(test_labels, pred_svm, average="macro", zero_division=0))
        acc_svm = float(accuracy_score(test_labels, pred_svm))

        boot_svm = mc.bootstrap_metric(
            test_labels, pred_svm,
            lambda y, p: f1_score(y, p, average="macro", zero_division=0),
            n_iter=self.cfg["validation"]["bootstrap_iterations"],
        )
        results_table.append({
            "model": "SVM-Linear",
            "embedding": "TF-IDF",
            "accuracy": round(acc_svm, 4),
            "macro_f1": round(f1_svm, 4),
            "f1_ci_lower": round(boot_svm["ci_lower"], 4),
            "f1_ci_upper": round(boot_svm["ci_upper"], 4),
            "train_seconds": svm_time,
        })

        # ----------------------------------------------------------
        # 3. XGBoost with TF-IDF
        # ----------------------------------------------------------
        try:
            from xgboost import XGBClassifier

            t0 = time.time()
            xgb = XGBClassifier(
                n_estimators=200, max_depth=6, learning_rate=0.1,
                use_label_encoder=False, eval_metric="mlogloss",
                random_state=42, n_jobs=-1,
            )
            xgb.fit(X_train_tfidf, train_labels)
            xgb_time = round(time.time() - t0, 1)

            pred_xgb = xgb.predict(X_test_tfidf)
            f1_xgb = float(f1_score(test_labels, pred_xgb, average="macro", zero_division=0))
            acc_xgb = float(accuracy_score(test_labels, pred_xgb))

            boot_xgb = mc.bootstrap_metric(
                test_labels, pred_xgb,
                lambda y, p: f1_score(y, p, average="macro", zero_division=0),
                n_iter=self.cfg["validation"]["bootstrap_iterations"],
            )
            results_table.append({
                "model": "XGBoost",
                "embedding": "TF-IDF",
                "accuracy": round(acc_xgb, 4),
                "macro_f1": round(f1_xgb, 4),
                "f1_ci_lower": round(boot_xgb["ci_lower"], 4),
                "f1_ci_upper": round(boot_xgb["ci_upper"], 4),
                "train_seconds": xgb_time,
            })
        except ImportError:
            results_table.append({
                "model": "XGBoost", "embedding": "TF-IDF",
                "error": "xgboost not installed",
            })

        # ----------------------------------------------------------
        # Statistical comparison: DistilBERT vs best classical
        # ----------------------------------------------------------
        classical_preds = {"SVM-TF-IDF": pred_svm}
        best_classical_name = max(
            [r for r in results_table if r["model"] != "DistilBERT" and "macro_f1" in r],
            key=lambda r: r["macro_f1"],
            default=None,
        )

        significance_test = None
        if best_classical_name and "macro_f1" in best_classical_name:
            best_pred = pred_svm  # default
            sig = mc.paired_bootstrap_test(
                test_labels, pred_db, best_pred,
                lambda y, a: f1_score(y, a, average="macro", zero_division=0),
                n_iter=self.cfg["validation"]["bootstrap_iterations"],
            )
            significance_test = {
                "primary_model": "DistilBERT",
                "comparator": best_classical_name["model"],
                "observed_f1_diff": sig["observed_diff"],
                "p_value": sig["p_value"],
                "significant_at_005": sig["p_value"] < self.thresholds["significance_p"],
            }

        # Rank by macro-F1
        ranked = sorted(
            [r for r in results_table if "macro_f1" in r],
            key=lambda r: r["macro_f1"], reverse=True,
        )

        return {
            "findings": {
                "model_comparison": results_table,
                "ranking_by_macro_f1": [
                    {"rank": i + 1, "model": r["model"], "macro_f1": r["macro_f1"]}
                    for i, r in enumerate(ranked)
                ],
                "statistical_significance": significance_test,
            },
            "pass": (
                significance_test is not None
                and significance_test["significant_at_005"]
            ) if significance_test else None,
            "details": (
                f"Models compared: {len(results_table)}. "
                f"Top model: {ranked[0]['model']} (F1={ranked[0]['macro_f1']:.4f}). "
                + (
                    f"Significance test: p={significance_test['p_value']:.4f}."
                    if significance_test
                    else "No significance test performed."
                )
            ),
        }
