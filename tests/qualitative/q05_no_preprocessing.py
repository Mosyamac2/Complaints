"""
Q-05  Minimal Text Preprocessing for Classical Models
=======================================================
Checks the tokenize function for stopword removal, lemmatization,
and lowercasing.  Measures stopword prevalence in the token stream.
"""
import re
from collections import Counter

from tests.base import BaseTest
from common.source_inspector import SourceInspector
from common.data_loader import DataLoader

# Minimal English stopword list (avoids NLTK download requirement)
STOPWORDS = set(
    "a about above after again against all am an and any are aren as at be because been "
    "before being below between both but by can could did didn do does doesn doing don "
    "down during each few for from further get got had has hasn have having he her here "
    "hers herself him himself his how if in into is isn it its itself just let ll me might "
    "more most mustn my myself no nor not now of off on once only or other our ours "
    "ourselves out over own re same shan she should shouldn so some such than that the "
    "their theirs them themselves then there these they this those through to too under "
    "until up us very was wasn we were weren what when where which while who whom why will "
    "with won would wouldn you your yours yourself yourselves".split()
)


class TestQ05(BaseTest):
    test_id = "Q-05"
    test_name = "No Stopwords/Lemmatization (Classical ML)"
    test_type = "qualitative"

    def run(self) -> dict:
        inspector = SourceInspector(self.cfg["paths"]["model_source_dir"])
        info = inspector.check_preprocessing()

        # Empirical: tokenize a sample of narratives and count stopwords
        loader = DataLoader(self.cfg)
        df = loader.load_raw_dataframe()
        sample = df[self.cfg["data"]["input_col"]].sample(
            n=min(2000, len(df)), random_state=42
        )

        total_tokens = 0
        stopword_tokens = 0
        oov_upper = 0  # tokens with uppercase that lowercase would match
        token_counter = Counter()

        for text in sample:
            tokens = DataLoader.simple_tokenize(text)
            total_tokens += len(tokens)
            for t in tokens:
                token_counter[t] += 1
                if t.lower() in STOPWORDS:
                    stopword_tokens += 1
                if t != t.lower() and t[0].isupper():
                    oov_upper += 1

        stopword_pct = round(100.0 * stopword_tokens / max(total_tokens, 1), 2)
        uppercase_pct = round(100.0 * oov_upper / max(total_tokens, 1), 2)

        # Top 30 most frequent tokens
        top30 = token_counter.most_common(30)
        top30_stopwords = [w for w, _ in top30 if w.lower() in STOPWORDS]

        return {
            "findings": {
                "has_stopword_removal": info["has_stopword_removal"],
                "has_lemmatization": info["has_lemmatization"],
                "has_lowercasing": info["has_lowercasing"],
                "sample_size": len(sample),
                "total_tokens_analysed": total_tokens,
                "stopword_token_pct": stopword_pct,
                "uppercase_mismatch_pct": uppercase_pct,
                "top_30_tokens": top30,
                "stopwords_in_top_30": top30_stopwords,
            },
            "pass": info["has_stopword_removal"] and info["has_lowercasing"],
            "details": (
                f"Stopword removal: {info['has_stopword_removal']}. "
                f"Lemmatization: {info['has_lemmatization']}. "
                f"Lowercasing: {info['has_lowercasing']}. "
                f"Stopwords comprise {stopword_pct}% of tokens. "
                f"{len(top30_stopwords)}/30 top tokens are stopwords. "
                "MEDIUM: Stopwords dilute averaged embeddings for SVM/XGBoost. "
                "Recommendation: add stopword removal and lowercasing for the "
                "classical-ML branch."
            ),
        }
