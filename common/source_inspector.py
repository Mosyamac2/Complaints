"""
Static source-code inspection utilities.
Reads the original model source files and extracts specific patterns,
parameter values, and structural features for qualitative audit.
"""
import ast
import os
import re
from typing import Any, Dict, List, Optional


class SourceInspector:
    """Inspect the original model source code (processing.py, model_funcs.py,
    _distilbert.py) without importing / executing them."""

    def __init__(self, source_dir: str):
        self.source_dir = source_dir
        self._file_cache: Dict[str, str] = {}

    def _read(self, filename: str) -> str:
        if filename not in self._file_cache:
            path = os.path.join(self.source_dir, filename)
            with open(path, "r", encoding="utf-8") as f:
                self._file_cache[filename] = f.read()
        return self._file_cache[filename]

    def read_lines(self, filename: str) -> List[str]:
        return self._read(filename).splitlines()

    # ------------------------------------------------------------------
    # Generic helpers
    # ------------------------------------------------------------------
    def find_assignment(self, filename: str, var_name: str) -> Optional[str]:
        """Find the first top-level assignment of var_name and return
        the right-hand-side as a string."""
        for line in self.read_lines(filename):
            stripped = line.strip()
            pattern = rf"^{re.escape(var_name)}\s*="
            if re.match(pattern, stripped):
                return stripped.split("=", 1)[1].strip()
        return None

    def find_function_call_in_main(
        self, filename: str, func_name: str
    ) -> List[Dict[str, Any]]:
        """Find all calls to func_name inside if __name__ == '__main__' block."""
        source = self._read(filename)
        tree = ast.parse(source)
        results = []
        for node in ast.walk(tree):
            if isinstance(node, ast.If):
                # Check for __name__ == "__main__"
                try:
                    test = node.test
                    if (
                        isinstance(test, ast.Compare)
                        and isinstance(test.left, ast.Name)
                        and test.left.id == "__name__"
                    ):
                        for child in ast.walk(node):
                            if isinstance(child, ast.Call):
                                fn = child.func
                                name = None
                                if isinstance(fn, ast.Name):
                                    name = fn.id
                                elif isinstance(fn, ast.Attribute):
                                    name = fn.attr
                                if name == func_name:
                                    results.append({
                                        "lineno": child.lineno,
                                        "col": child.col_offset,
                                    })
                except Exception:
                    pass
        return results

    def get_main_block_lines(self, filename: str) -> List[str]:
        """Return lines inside the if __name__ == '__main__' block."""
        lines = self.read_lines(filename)
        in_main = False
        main_lines = []
        main_indent = None
        for line in lines:
            stripped = line.strip()
            if stripped.startswith("if __name__"):
                in_main = True
                continue
            if in_main:
                if stripped == "":
                    main_lines.append(line)
                    continue
                indent = len(line) - len(line.lstrip())
                if main_indent is None:
                    main_indent = indent
                if indent >= main_indent:
                    main_lines.append(stripped)
                else:
                    break
        return main_lines

    def function_source(self, filename: str, func_name: str) -> Optional[str]:
        """Extract the full source of a function definition."""
        source = self._read(filename)
        tree = ast.parse(source)
        lines = source.splitlines()
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                if node.name == func_name:
                    start = node.lineno - 1
                    end = node.end_lineno
                    return "\n".join(lines[start:end])
        return None

    # ------------------------------------------------------------------
    # Specific inspections for known issues
    # ------------------------------------------------------------------
    def check_sample_rate(self) -> dict:
        """Q-01: Read SAMPLE_RATE from processing.py."""
        val = self.find_assignment("processing.py", "SAMPLE_RATE")
        return {
            "raw_value": val,
            "parsed": float(val) if val else None,
        }

    def check_main_operation_order(self) -> dict:
        """Q-02: Determine the order of operations in the main block."""
        main_lines = self.get_main_block_lines("processing.py")
        ops = []
        for line in main_lines:
            if "compile_data" in line:
                ops.append("compile_data")
            elif "tokenize" in line and "undersampling" not in line:
                ops.append("tokenize")
            elif "undersampling" in line:
                ops.append("undersampling")
            elif "split_data" in line:
                ops.append("train_test_split")
            elif "build_embeddings" in line:
                ops.append("build_embeddings")
        return {
            "operation_order": ops,
            "undersampling_before_split": (
                "undersampling" in ops
                and "train_test_split" in ops
                and ops.index("undersampling") < ops.index("train_test_split")
            ),
        }

    def check_stratification(self) -> dict:
        """Q-03: Check if stratify is used in train_test_split."""
        src = self.function_source("processing.py", "split_data") or ""
        has_stratify = "stratify" in src
        return {"has_stratify": has_stratify, "function_source": src}

    def check_label_encoding(self) -> dict:
        """Q-04: Check if .cat.codes is used."""
        src = self.function_source("processing.py", "compile_data") or ""
        uses_cat_codes = ".cat.codes" in src
        has_fixed_map = "label_map" in src and "{" in src and ":" in src
        return {
            "uses_cat_codes": uses_cat_codes,
            "has_explicit_fixed_map": has_fixed_map,
            "function_source": src,
        }

    def check_preprocessing(self) -> dict:
        """Q-05: Check tokenize function for stopwords / lemmatization."""
        src = self.function_source("processing.py", "tokenize") or ""
        checks = {
            "has_stopword_removal": "stopword" in src.lower(),
            "has_lemmatization": "lemma" in src.lower() or "stemm" in src.lower(),
            "has_lowercasing": ".lower()" in src,
            "function_source": src,
        }
        return checks

    def check_double_tokenization(self) -> dict:
        """Q-06: Check if BERT receives re-joined tokens."""
        src = self.function_source("model_funcs.py", "bert_processing") or ""
        has_join = "' '.join" in src or '".join' in src
        return {"re_joins_tokens": has_join, "function_source": src}

    def check_embedding_averaging(self) -> dict:
        """Q-07: Check create_doc_vecs for simple averaging."""
        src = self.function_source("model_funcs.py", "create_doc_vecs") or ""
        uses_simple_avg = "np.add" in src and "/ n_words" in src
        uses_tfidf_weights = "tfidf" in src.lower() or "idf" in src.lower()
        return {
            "uses_simple_average": uses_simple_avg,
            "uses_tfidf_weighting": uses_tfidf_weights,
            "function_source": src,
        }

    def check_max_len(self) -> dict:
        """Q-08: Read MAX_LEN from _distilbert.py."""
        val = self.find_assignment("_distilbert.py", "MAX_LEN")
        return {"raw_value": val, "parsed": int(val) if val else None}

    def check_cross_validation(self) -> dict:
        """Q-09: Search all files for cross-validation usage."""
        cv_patterns = ["StratifiedKFold", "KFold", "cross_val", "CrossValidator"]
        found = {}
        for fname in ("processing.py", "model_funcs.py", "_distilbert.py"):
            src = self._read(fname)
            found[fname] = any(p in src for p in cv_patterns)
        return {"any_cv_found": any(found.values()), "per_file": found}

    def check_test_as_validation(self) -> dict:
        """Q-10: Check if test_data is used as validation_data in BERT training."""
        src_bert = self.function_source("model_funcs.py", "bert_train") or ""
        src_main = self._read("_distilbert.py")
        return {
            "bert_train_uses_test_as_val": "validation_data" in src_bert
            and "test_data" in src_bert,
            "main_passes_test_data": "bert_train(MODEL, train_data, test_data" in src_main,
            "bert_train_source": src_bert,
        }

    def check_augmentation_bug(self) -> dict:
        """Q-11: Check synonym augmentation for bugs and disabled status."""
        src = self.function_source("processing.py", "sentence_aug_synonym") or ""
        has_global_ref_bug = "train_x[0]" in src
        aug_p = self.find_assignment("processing.py", "AUG_P")
        aug_return_p = self.find_assignment("processing.py", "AUG_RETURN_P")
        main_lines = self.get_main_block_lines("processing.py")
        aug_commented_out = any(
            "sentence_aug_synonym" in l and l.strip().startswith("#")
            for l in self.read_lines("processing.py")
        )
        return {
            "has_train_x_global_ref_bug": has_global_ref_bug,
            "AUG_P": aug_p,
            "AUG_RETURN_P": aug_return_p,
            "augmentation_commented_out": aug_commented_out,
            "function_source": src,
        }

    def check_temporal_validation(self) -> dict:
        """Q-12: Check for any temporal / date-based splitting."""
        all_source = ""
        for fname in ("processing.py", "model_funcs.py", "_distilbert.py"):
            all_source += self._read(fname)
        date_patterns = ["date_received", "date_sent", "temporal", "time_split",
                         "timeseries", "chronolog"]
        found = [p for p in date_patterns if p in all_source.lower()]
        return {"temporal_patterns_found": found, "has_temporal_split": len(found) > 0}
