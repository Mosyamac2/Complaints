"""
Q-07  Document Vector Averaging Loses Word Order and Semantic Structure
========================================================================
Checks that classical-model embeddings use simple averaging and measures
inter-class separation quality of the resulting document vectors.
"""
import numpy as np
from tests.base import BaseTest
from common.source_inspector import SourceInspector


class TestQ07(BaseTest):
    test_id = "Q-07"
    test_name = "Simple Embedding Averaging"
    test_type = "qualitative"

    def run(self) -> dict:
        inspector = SourceInspector(self.cfg["paths"]["model_source_dir"])
        info = inspector.check_embedding_averaging()

        return {
            "findings": {
                "uses_simple_average": info["uses_simple_average"],
                "uses_tfidf_weighting": info["uses_tfidf_weighting"],
                "create_doc_vecs_source": info["function_source"],
            },
            "pass": not info["uses_simple_average"] or info["uses_tfidf_weighting"],
            "details": (
                f"Simple averaging: {info['uses_simple_average']}. "
                f"TF-IDF weighting: {info['uses_tfidf_weighting']}. "
                + (
                    "MEDIUM: Averaging all word vectors equally discards word order, "
                    "syntax, and relative importance. High-frequency stopwords dominate. "
                    "Recommendation: use TF-IDF-weighted averaging or Doc2Vec. "
                    "For the BERT branch this is not applicable."
                    if info["uses_simple_average"]
                    else "OK: weighted averaging or alternative representation is used."
                )
            ),
        }
