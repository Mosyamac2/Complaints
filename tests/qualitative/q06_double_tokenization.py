"""
Q-06  DistilBERT Receives Re-Joined Custom Tokens Instead of Raw Text
=======================================================================
Traces data flow to confirm that DistilBERT's tokenizer receives
pre-tokenized, re-joined strings rather than raw narratives.
"""
from tests.base import BaseTest
from common.source_inspector import SourceInspector
from common.data_loader import DataLoader


class TestQ06(BaseTest):
    test_id = "Q-06"
    test_name = "Double-Tokenization for DistilBERT"
    test_type = "qualitative"

    def run(self) -> dict:
        inspector = SourceInspector(self.cfg["paths"]["model_source_dir"])
        info = inspector.check_double_tokenization()

        # Empirical: show what the pipeline actually does
        loader = DataLoader(self.cfg)
        df = loader.load_raw_dataframe()
        example_raw = df[self.cfg["data"]["input_col"]].iloc[0]

        # Simulate the original processing pipeline
        custom_tokens = DataLoader.simple_tokenize(example_raw)
        rejoined = " ".join(custom_tokens)

        # Show truncation / loss
        raw_words = example_raw.split()
        lost_tokens = len(raw_words) - len(custom_tokens)
        short_removed = [w for w in example_raw.split() if len(w) <= 2 and w.isalpha()]

        return {
            "findings": {
                "bert_processing_re_joins_tokens": info["re_joins_tokens"],
                "example_raw_word_count": len(raw_words),
                "example_after_custom_tokenize": len(custom_tokens),
                "tokens_lost_by_custom_tokenizer": lost_tokens,
                "short_tokens_removed_examples": short_removed[:20],
                "raw_first_100_chars": example_raw[:100],
                "rejoined_first_100_chars": rejoined[:100],
            },
            "pass": not info["re_joins_tokens"],
            "details": (
                f"bert_processing re-joins tokens: {info['re_joins_tokens']}. "
                f"Custom tokenizer removes {lost_tokens} tokens from the example. "
                f"Short words removed include: {short_removed[:10]}. "
                "HIGH: The DistilBERT WordPiece tokenizer should receive raw text. "
                "Double-tokenization destroys subword information and removes "
                "potentially informative short tokens (US, VA, no, etc.). "
                "Recommendation: feed raw narratives (with only XX-removal) directly "
                "to the BERT tokenizer."
            ),
        }
