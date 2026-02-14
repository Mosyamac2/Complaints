#!/usr/bin/env python3
"""
Model Validation Runner
========================
Usage:
    python runner.py                          # Run ALL tests
    python runner.py Q-01 Q-02 T-01 T-05     # Run specific tests
    python runner.py --qualitative            # Run all qualitative
    python runner.py --quantitative           # Run all quantitative
    python runner.py --config path/to/cfg.yaml
    python runner.py --output results/out.json

The runner discovers, instantiates, and executes each test, then
writes a consolidated JSON report.
"""
import argparse
import json
import os
import sys
import time
from typing import Dict, Type

# Ensure project root is on the path
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from tests.base import BaseTest
from common.config import load_config
from common.utils import json_serializable, ensure_dir, set_seed

# =====================================================================
# Test Registry – maps test IDs to their implementing classes
# =====================================================================

REGISTRY: Dict[str, Type[BaseTest]] = {}


def _register_all():
    """Import and register every test module."""
    # Qualitative tests
    from tests.qualitative.q01_subsampling import TestQ01
    from tests.qualitative.q02_undersample_before_split import TestQ02
    from tests.qualitative.q03_no_stratification import TestQ03
    from tests.qualitative.q04_label_encoding import TestQ04
    from tests.qualitative.q05_no_preprocessing import TestQ05
    from tests.qualitative.q06_double_tokenization import TestQ06
    from tests.qualitative.q07_embedding_averaging import TestQ07
    from tests.qualitative.q08_max_len_truncation import TestQ08
    from tests.qualitative.q09_no_cross_validation import TestQ09
    from tests.qualitative.q10_test_as_validation import TestQ10
    from tests.qualitative.q11_buggy_augmentation import TestQ11
    from tests.qualitative.q12_no_temporal_validation import TestQ12

    # Quantitative tests
    from tests.quantitative.t01_per_class_metrics import TestT01
    from tests.quantitative.t02_confusion_matrix import TestT02
    from tests.quantitative.t03_length_sensitivity import TestT03
    from tests.quantitative.t04_imbalance_impact import TestT04
    from tests.quantitative.t05_calibration import TestT05
    from tests.quantitative.t06_low_confidence import TestT06
    from tests.quantitative.t07_cross_embedding_benchmark import TestT07
    from tests.quantitative.t08_adversarial_perturbations import TestT08
    from tests.quantitative.t09_temporal_stability import TestT09
    from tests.quantitative.t10_feature_attribution import TestT10
    from tests.quantitative.t11_borderline_misclassification import TestT11
    from tests.quantitative.t12_learning_curve import TestT12
    from tests.quantitative.t13_hyperparameter_sensitivity import TestT13
    from tests.quantitative.t14_bootstrap_significance import TestT14

    for cls in [
        TestQ01, TestQ02, TestQ03, TestQ04, TestQ05, TestQ06,
        TestQ07, TestQ08, TestQ09, TestQ10, TestQ11, TestQ12,
        TestT01, TestT02, TestT03, TestT04, TestT05, TestT06,
        TestT07, TestT08, TestT09, TestT10, TestT11, TestT12,
        TestT13, TestT14,
    ]:
        REGISTRY[cls.test_id] = cls


# =====================================================================
# Helpers
# =====================================================================

ALL_QUALITATIVE = [f"Q-{i:02d}" for i in range(1, 13)]
ALL_QUANTITATIVE = [f"T-{i:02d}" for i in range(1, 15)]
ALL_TESTS = ALL_QUALITATIVE + ALL_QUANTITATIVE


def resolve_test_ids(args) -> list:
    """Determine which test IDs to run from CLI arguments."""
    ids = []
    if args.qualitative:
        ids.extend(ALL_QUALITATIVE)
    if args.quantitative:
        ids.extend(ALL_QUANTITATIVE)
    if args.tests:
        # Normalise: accept "Q01", "q-01", "Q-1", etc.
        for raw in args.tests:
            normalised = raw.upper().strip()
            if not normalised.startswith(("Q-", "T-")):
                # Try adding dash: Q01 -> Q-01
                normalised = normalised[0] + "-" + normalised[1:].lstrip("-")
            # Ensure zero-padded
            parts = normalised.split("-")
            if len(parts) == 2:
                normalised = f"{parts[0]}-{int(parts[1]):02d}"
            ids.append(normalised)
    if not ids:
        ids = ALL_TESTS
    # Deduplicate, preserve order
    seen = set()
    unique = []
    for i in ids:
        if i not in seen:
            seen.add(i)
            unique.append(i)
    return unique


# =====================================================================
# Main
# =====================================================================

def main():
    parser = argparse.ArgumentParser(
        description="CFPB NLP Model Validation Runner",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument(
        "tests", nargs="*", help="Test IDs to run (e.g. Q-01 T-05). Default: all."
    )
    parser.add_argument(
        "--qualitative", action="store_true", help="Run all qualitative tests."
    )
    parser.add_argument(
        "--quantitative", action="store_true", help="Run all quantitative tests."
    )
    parser.add_argument(
        "--config", default=None,
        help="Path to config.yaml (default: <project_root>/config.yaml).",
    )
    parser.add_argument(
        "--output", default=None,
        help="Output JSON path (default: results/validation_report.json).",
    )
    parser.add_argument(
        "--seed", type=int, default=42, help="Random seed."
    )
    args = parser.parse_args()

    # Load config
    cfg = load_config(args.config)
    set_seed(args.seed)

    # Resolve output path
    output_path = args.output or os.path.join(cfg["paths"]["output_dir"], "validation_report.json")
    ensure_dir(os.path.dirname(output_path))

    # Register tests
    _register_all()

    # Resolve which tests to run
    test_ids = resolve_test_ids(args)
    print(f"{'='*60}")
    print(f"  CFPB NLP Model Validation")
    print(f"  Tests to run: {len(test_ids)}")
    print(f"  IDs: {', '.join(test_ids)}")
    print(f"{'='*60}\n")

    # Validate IDs
    unknown = [tid for tid in test_ids if tid not in REGISTRY]
    if unknown:
        print(f"WARNING: Unknown test IDs (skipping): {unknown}")
        test_ids = [tid for tid in test_ids if tid in REGISTRY]

    # Execute
    results = []
    total_t0 = time.time()

    for tid in test_ids:
        cls = REGISTRY[tid]
        test_instance = cls(cfg)
        print(f"[{tid}] {test_instance.test_name} ... ", end="", flush=True)
        result = test_instance.execute()
        status_icon = (
            "PASS" if result.get("pass") is True
            else "FAIL" if result.get("pass") is False
            else "INFO" if result.get("pass") is None
            else "ERR" if result.get("status") == "error"
            else "????"
        )
        elapsed = result.get("elapsed_seconds", "?")
        print(f"{status_icon} ({elapsed}s)")
        results.append(result)

    total_elapsed = round(time.time() - total_t0, 2)

    # Aggregate summary
    n_pass = sum(1 for r in results if r.get("pass") is True)
    n_fail = sum(1 for r in results if r.get("pass") is False)
    n_info = sum(1 for r in results if r.get("pass") is None and r.get("status") == "success")
    n_err = sum(1 for r in results if r.get("status") == "error")

    report = {
        "metadata": {
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "total_tests_run": len(results),
            "total_elapsed_seconds": total_elapsed,
            "seed": args.seed,
            "config_path": args.config or "config.yaml",
        },
        "summary": {
            "passed": n_pass,
            "failed": n_fail,
            "informational": n_info,
            "errors": n_err,
            "pass_rate": (
                round(n_pass / (n_pass + n_fail), 4) if (n_pass + n_fail) > 0 else None
            ),
        },
        "qualitative_results": [r for r in results if r.get("test_type") == "qualitative"],
        "quantitative_results": [r for r in results if r.get("test_type") == "quantitative"],
    }
    report = json_serializable(report)

    # Write output
    with open(output_path, "w") as f:
        json.dump(report, f, indent=2, default=str)

    # Console summary
    print(f"\n{'='*60}")
    print(f"  VALIDATION COMPLETE")
    print(f"  Passed: {n_pass}  |  Failed: {n_fail}  |  Info: {n_info}  |  Errors: {n_err}")
    print(f"  Total time: {total_elapsed}s")
    print(f"  Report saved to: {output_path}")
    print(f"{'='*60}")

    # Exit code: non-zero if any failures
    sys.exit(1 if n_fail > 0 else 0)


if __name__ == "__main__":
    main()
