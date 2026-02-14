# CFPB NLP Model Validation Project

## Overview

This project implements the full Model Validation Methodology for the CFPB Consumer Complaint NLP Classification model. It contains **26 automated validation tests** (12 qualitative + 14 quantitative) that systematically assess the model pipeline for correctness, robustness, and statistical reliability.

## Project Structure

```
validation_project/
├── runner.py                          # Main launcher (entry point)
├── config.yaml                        # All configuration & thresholds
├── requirements.txt                   # Python dependencies
├── README.md
├── common/                            # Shared utilities
│   ├── __init__.py
│   ├── config.py                      # YAML config loader
│   ├── data_loader.py                 # Data loading, splitting, model inference
│   ├── metrics.py                     # Shared metric computations (F1, ECE, bootstrap)
│   ├── source_inspector.py            # AST-based source code analysis
│   └── utils.py                       # Seeds, serialisation, filesystem helpers
├── tests/
│   ├── base.py                        # BaseTest abstract class
│   ├── qualitative/                   # 12 qualitative inspection tests
│   │   ├── q01_subsampling.py         # Q-01: Aggressive 7.5% subsampling
│   │   ├── q02_undersample_before_split.py  # Q-02: Rebalancing before split
│   │   ├── q03_no_stratification.py   # Q-03: Missing stratify param
│   │   ├── q04_label_encoding.py      # Q-04: Non-deterministic .cat.codes
│   │   ├── q05_no_preprocessing.py    # Q-05: No stopwords/lemmatization
│   │   ├── q06_double_tokenization.py # Q-06: BERT gets re-joined tokens
│   │   ├── q07_embedding_averaging.py # Q-07: Simple embedding averaging
│   │   ├── q08_max_len_truncation.py  # Q-08: MAX_LEN=150 truncation
│   │   ├── q09_no_cross_validation.py # Q-09: Single split, no CV
│   │   ├── q10_test_as_validation.py  # Q-10: Test set used for early stopping
│   │   ├── q11_buggy_augmentation.py  # Q-11: Broken synonym augmentation
│   │   └── q12_no_temporal_validation.py  # Q-12: No date-based split
│   └── quantitative/                  # 14 quantitative measurement tests
│       ├── t01_per_class_metrics.py   # T-01: Unbiased per-class P/R/F1
│       ├── t02_confusion_matrix.py    # T-02: Normalised confusion analysis
│       ├── t03_length_sensitivity.py  # T-03: Performance vs narrative length
│       ├── t04_imbalance_impact.py    # T-04: Natural vs rebalanced distribution
│       ├── t05_calibration.py         # T-05: ECE & reliability diagram
│       ├── t06_low_confidence.py      # T-06: Ambiguous prediction zone
│       ├── t07_cross_embedding_benchmark.py  # T-07: Model comparison
│       ├── t08_adversarial_perturbations.py  # T-08: Robustness to perturbations
│       ├── t09_temporal_stability.py  # T-09: Out-of-time validation
│       ├── t10_feature_attribution.py # T-10: LIME explainability audit
│       ├── t11_borderline_misclassification.py  # T-11: Near-miss analysis
│       ├── t12_learning_curve.py      # T-12: Sample size sensitivity
│       ├── t13_hyperparameter_sensitivity.py  # T-13: HP sweep (GPU required)
│       ├── t14_bootstrap_significance.py  # T-14: Bootstrap CIs & significance
└── results/                           # Output directory
```

## Prerequisites

```bash
pip install -r requirements.txt
python -m nltk.downloader wordnet omw-1.4   # For T-08 synonym perturbations
```

## Setup

1. **Edit `config.yaml`** – update all file paths under `paths:` to point to your actual data, model files, and source code directory.

2. **Required files**:
   - Raw CFPB complaints CSV (`paths.raw_data`)
   - Original model source directory (`paths.model_source_dir`) containing `processing.py`, `model_funcs.py`, `_distilbert.py`
   - Trained DistilBERT model in `.h5` format (`paths.distilbert_model`) – required for quantitative tests T-01 through T-14
   - The qualitative tests (Q-01 through Q-12) only need the source code and raw data.

## Usage

```bash
# Run ALL 26 tests
python runner.py

# Run specific tests by ID
python runner.py Q-01 Q-02 T-01 T-05

# Run only qualitative tests (no trained model needed)
python runner.py --qualitative

# Run only quantitative tests
python runner.py --quantitative

# Custom config and output
python runner.py --config my_config.yaml --output results/my_report.json

# Mix and match
python runner.py --qualitative T-12 T-14 --output quick_check.json
```

## Output

The runner produces a structured JSON report at the output path:

```json
{
  "metadata": {
    "timestamp": "2026-02-14T15:30:00",
    "total_tests_run": 26,
    "total_elapsed_seconds": 245.3,
    "seed": 42
  },
  "summary": {
    "passed": 8,
    "failed": 12,
    "informational": 4,
    "errors": 2,
    "pass_rate": 0.4
  },
  "qualitative_results": [ ... ],
  "quantitative_results": [ ... ]
}
```

Each test result contains:
- `test_id`, `test_name`, `test_type`
- `status`: "success" or "error"
- `pass`: `true`, `false`, or `null` (informational)
- `findings`: detailed measurements and observations
- `details`: human-readable summary
- `elapsed_seconds`: execution time

## Test Dependencies

| Tests | Requires Trained Model | Requires GPU | Typical Runtime |
|-------|----------------------|--------------|-----------------|
| Q-01 to Q-12 | No | No | < 1 min each |
| T-01 to T-06 | Yes | Recommended | 2-10 min each |
| T-07 | Yes | Recommended | 10-30 min |
| T-08 | Yes | Recommended | 5-15 min |
| T-09 | Yes (+ date column) | Recommended | 5-10 min |
| T-10 | Yes | Recommended | 15-45 min (LIME) |
| T-11 | Yes | Recommended | 5-10 min |
| T-12 | No (uses SVM proxy) | No | 5-15 min |
| T-13 | Retrains model | **Required** | 2-8 hours |
| T-14 | Yes | Recommended | 5-15 min |

## Adding New Tests

1. Create a new file in `tests/qualitative/` or `tests/quantitative/`
2. Define a class inheriting from `BaseTest`
3. Set `test_id`, `test_name`, `test_type`
4. Implement the `run()` method returning `{"findings": ..., "pass": ..., "details": ...}`
5. Import and register in `runner.py::_register_all()`
