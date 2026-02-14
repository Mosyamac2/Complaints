"""
Q-08  DistilBERT MAX_LEN=150 Truncates a Significant Fraction of Narratives
=============================================================================
Reads MAX_LEN from source, computes subword token length distribution,
and quantifies the fraction of narratives truncated.
"""
import numpy as np
from tests.base import BaseTest
from common.source_inspector import SourceInspector
from common.data_loader import DataLoader


class TestQ08(BaseTest):
    test_id = "Q-08"
    test_name = "MAX_LEN=150 Truncation"
    test_type = "qualitative"

    def run(self) -> dict:
        inspector = SourceInspector(self.cfg["paths"]["model_source_dir"])
        ml_info = inspector.check_max_len()
        max_len = ml_info["parsed"] or self.cfg["model"]["max_len"]

        loader = DataLoader(self.cfg)
        df = loader.load_raw_dataframe()
        narratives = df[self.cfg["data"]["input_col"]]

        # Sample for efficiency (subword tokenization can be slow on 160k texts)
        sample = narratives.sample(n=min(5000, len(narratives)), random_state=42)

        tokenizer = loader.get_distilbert_tokenizer()

        word_lengths = sample.apply(lambda t: len(t.split()))
        subword_lengths = sample.apply(
            lambda t: len(tokenizer.encode(t, add_special_tokens=True))
        )

        sw_arr = subword_lengths.values
        truncated_mask = sw_arr > max_len
        pct_truncated = float(truncated_mask.mean() * 100)

        # Average tokens lost per truncated sample
        excess = sw_arr[truncated_mask] - max_len
        avg_tokens_lost = float(excess.mean()) if len(excess) > 0 else 0
        avg_pct_lost = float(
            (excess / sw_arr[truncated_mask]).mean() * 100
        ) if len(excess) > 0 else 0

        percentiles = {
            f"p{p}": int(np.percentile(sw_arr, p))
            for p in [25, 50, 75, 90, 95, 99]
        }

        return {
            "findings": {
                "MAX_LEN_in_source": ml_info["raw_value"],
                "max_len": max_len,
                "sample_size": len(sample),
                "subword_length_percentiles": percentiles,
                "mean_subword_length": round(float(sw_arr.mean()), 1),
                "pct_narratives_truncated": round(pct_truncated, 2),
                "avg_tokens_lost_per_truncated": round(avg_tokens_lost, 1),
                "avg_pct_content_lost_per_truncated": round(avg_pct_lost, 1),
                "word_length_mean": round(float(word_lengths.mean()), 1),
                "word_length_p95": int(np.percentile(word_lengths, 95)),
            },
            "pass": pct_truncated < 10,
            "details": (
                f"MAX_LEN = {max_len}. {pct_truncated:.1f}% of narratives exceed this "
                f"limit. Truncated narratives lose on average {avg_tokens_lost:.0f} "
                f"subword tokens ({avg_pct_lost:.1f}% of content). "
                f"Median subword length = {percentiles['p50']}, "
                f"95th percentile = {percentiles['p95']}. "
                + (
                    "HIGH: Substantial information loss. "
                    "Recommendation: increase MAX_LEN to 256 or 512."
                    if pct_truncated >= 10
                    else "Truncation affects a small minority of samples."
                )
            ),
        }
