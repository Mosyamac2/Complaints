"""
T-10  Feature Attribution / Explainability Audit
==================================================
Uses LIME to extract the most influential tokens per class and checks
for domain-relevant vs. spurious features.
"""
import numpy as np
from collections import Counter
from tests.base import BaseTest
from common.data_loader import DataLoader


# Domain-relevant keyword lists per class
DOMAIN_KEYWORDS = {
    "credit_reporting": {
        "credit", "report", "score", "bureau", "equifax", "experian", "transunion",
        "inquiry", "dispute", "inaccurate", "account", "reporting", "information",
        "error", "removal", "investigation", "negative", "late", "payment",
    },
    "debt_collection": {
        "debt", "collection", "collector", "owe", "owed", "agency", "harassment",
        "call", "calling", "phone", "letter", "validate", "validation", "cease",
        "garnish", "wage", "sue", "lawsuit", "creditor",
    },
    "mortgages_and_loans": {
        "mortgage", "loan", "payment", "refinance", "escrow", "foreclosure",
        "lender", "interest", "rate", "modification", "forbearance", "principal",
        "servicer", "student", "auto", "car", "property", "home",
    },
    "credit_card": {
        "card", "credit", "charge", "purchase", "transaction", "balance", "limit",
        "annual", "fee", "interest", "rate", "statement", "billing", "merchant",
        "dispute", "fraud", "unauthorized", "payment", "reward",
    },
    "retail_banking": {
        "account", "bank", "checking", "savings", "deposit", "withdraw", "transfer",
        "overdraft", "fee", "atm", "branch", "direct", "wire", "venmo", "zelle",
        "paypal", "money", "funds", "balance",
    },
}

# Potential leakage tokens
LEAKAGE_TOKENS = {
    "xxxx", "xx", "xxx", "2020", "2021", "company", "consumer", "complaint",
    "cfpb", "bureau", "submitted", "received",
}


class TestT10(BaseTest):
    test_id = "T-10"
    test_name = "Feature Attribution Audit"
    test_type = "quantitative"

    def run(self) -> dict:
        loader = DataLoader(self.cfg)

        split = loader.three_way_split()
        test_texts = split["test_texts"]
        test_labels = split["test_labels"]

        # Use a sample for LIME (it's slow)
        rng = np.random.RandomState(42)
        n_samples = min(200, len(test_texts))
        sample_idx = rng.choice(len(test_texts), size=n_samples, replace=False)
        sample_texts = test_texts[sample_idx]
        sample_labels = test_labels[sample_idx]

        # Build a prediction wrapper for LIME
        def predict_fn(texts):
            _, probs = loader.predict_distilbert(list(texts))
            return probs

        # Run LIME
        try:
            from lime.lime_text import LimeTextExplainer

            explainer = LimeTextExplainer(
                class_names=loader.class_names, random_state=42
            )

            # Collect top tokens per class
            class_top_tokens = {name: Counter() for name in loader.class_names}

            for i, (text, true_label) in enumerate(zip(sample_texts, sample_labels)):
                exp = explainer.explain_instance(
                    text, predict_fn, num_features=20,
                    labels=[int(true_label)], num_samples=100,
                )
                features = exp.as_list(label=int(true_label))
                cls_name = loader.inv_label_map[int(true_label)]
                for word, weight in features:
                    class_top_tokens[cls_name][word.lower()] += abs(weight)

            # Extract top-20 per class and check relevance
            attribution_results = {}
            overall_relevant_pct = []

            for cls_name in loader.class_names:
                top20 = class_top_tokens[cls_name].most_common(20)
                domain_kw = DOMAIN_KEYWORDS.get(cls_name, set())
                relevant = [
                    w for w, _ in top20 if w in domain_kw
                ]
                leakage = [
                    w for w, _ in top20 if w in LEAKAGE_TOKENS
                ]
                relevant_pct = len(relevant) / max(len(top20), 1)
                overall_relevant_pct.append(relevant_pct)

                attribution_results[cls_name] = {
                    "top_20_tokens": [(w, round(s, 4)) for w, s in top20],
                    "domain_relevant_count": len(relevant),
                    "domain_relevant_pct": round(relevant_pct, 2),
                    "potential_leakage_tokens": leakage,
                }

            avg_relevant = np.mean(overall_relevant_pct) if overall_relevant_pct else 0

            # Check top-50 for leakage
            all_leakage = set()
            for cls_data in attribution_results.values():
                all_leakage.update(cls_data["potential_leakage_tokens"])

            passed = (
                avg_relevant >= self.thresholds["attribution_relevant_pct"]
                and len(all_leakage) == 0
            )

            return {
                "findings": {
                    "n_samples_analysed": n_samples,
                    "per_class_attributions": attribution_results,
                    "avg_domain_relevant_pct": round(avg_relevant, 2),
                    "all_leakage_tokens_found": list(all_leakage),
                },
                "pass": passed,
                "details": (
                    f"Analysed {n_samples} samples via LIME. "
                    f"Average domain-relevant token rate: {avg_relevant:.0%} "
                    f"(threshold: >= {self.thresholds['attribution_relevant_pct']:.0%}). "
                    f"Leakage tokens found: {list(all_leakage) or 'none'}. "
                    f"Pass: {passed}."
                ),
            }

        except ImportError:
            return {
                "findings": {"error": "lime package not installed"},
                "pass": None,
                "details": "LIME not available. Install with: pip install lime",
            }
