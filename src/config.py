"""Shared configuration and centralized path management for the AI-generated text detection project."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# Data directories and files
DATA_DIR = ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
SAMPLED_DATA_DIR = DATA_DIR / "sampled"
SAMPLED_TRAIN_FILE = SAMPLED_DATA_DIR / "train" / "sample_train.csv"
SAMPLED_TEST_FILE = SAMPLED_DATA_DIR / "test" / "sample_test.csv"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
FEATURES_TRAIN_FILE = PROCESSED_DATA_DIR / "features_train.pkl"
FEATURES_TEST_FILE = PROCESSED_DATA_DIR / "features_test.pkl"
METADATA_DIR = DATA_DIR / "metadata"
DATASET_STATS_FILE = METADATA_DIR / "dataset_stats.json"
FEATURE_GROUPS_FILE = METADATA_DIR / "feature_groups.json"

# Results directories and output files
RESULTS_DIR = ROOT / "results"
METRICS_DIR = RESULTS_DIR / "experiment_metrics"
RESULTS_CSV_FILE = METRICS_DIR / "results_15_experiments.csv"
XGBOOST_RESULTS_CSV_FILE = METRICS_DIR / "results_xgboost_experiments.csv"
XGBOOST_SENSITIVITY_FILE = METRICS_DIR / "xgboost_sensitivity_excluding_prefix_overlap.csv"
PREDICTIONS_DIR = RESULTS_DIR / "predictions"
TEST_PREDICTIONS_FILE = PREDICTIONS_DIR / "test_predictions.csv"
XGBOOST_PREDICTIONS_FILE = PREDICTIONS_DIR / "test_predictions_xgboost.csv"
CONFUSION_DIR = RESULTS_DIR / "confusion_matrices"
CONFUSION_MATRICES_FILE = CONFUSION_DIR / "confusion_matrices.json"
XGBOOST_CONFUSION_MATRICES_FILE = CONFUSION_DIR / "confusion_matrices_xgboost.json"
ROC_DIR = RESULTS_DIR / "roc_curves"
ROC_POINTS_FILE = ROC_DIR / "roc_points.json"
FEATURE_ANALYSIS_DIR = RESULTS_DIR / "feature_analysis"
FEATURE_EFFECT_SIZES_FILE = FEATURE_ANALYSIS_DIR / "feature_effect_sizes_train.csv"
MODEL_INTERPRETATION_FILE = FEATURE_ANALYSIS_DIR / "model_interpretation.json"
DOMAIN_ANALYSIS_DIR = RESULTS_DIR / "domain_analysis"
PER_DOMAIN_ACCURACY_FILE = DOMAIN_ANALYSIS_DIR / "per_domain_accuracy.csv"
STATS_DIR = RESULTS_DIR / "statistical_tests"
MCNEMAR_TESTS_FILE = STATS_DIR / "mcnemar_tests.csv"
FIG_DIR = RESULTS_DIR / "figures"

# Logs directory
LOGS_DIR = ROOT / "logs"
RUN_LOG_FILE = LOGS_DIR / "run_log.txt"
XGBOOST_LOG_FILE = LOGS_DIR / "xgboost_run_log.txt"

# Experiment reproducibility and sampling parameters (unchanged from original study)
SEED = 42

# Sampling plan (per domain, per class). 10 MAGE domains.
TRAIN_PER_CLASS_PER_DOMAIN = 600
TEST_PER_CLASS_PER_DOMAIN = 200
MIN_WORDS = 30

# TF-IDF settings (vectoriser is always fitted on training text only)
TFIDF_MAX_FEATURES = 10000
TFIDF_NGRAMS = (1, 2)
TFIDF_MIN_DF = 5

# Classifier settings (fixed, library-default style; no tuning on test data)
RF_TREES = 200
BOOTSTRAP_RESAMPLES = 1000

# Label coding used in this project (NOTE: MAGE's own coding is the reverse: 1 = human, 0 = machine)
HUMAN, AI = 0, 1


def raw_split_file(split: str) -> Path:
    """Return path to raw MAGE CSV file for the given split ('train' or 'test')."""
    return RAW_DATA_DIR / f"{split}.csv"


def sampled_split_file(split: str) -> Path:
    """Return path to sampled CSV file for the given split ('train' or 'test')."""
    if split == "train":
        return SAMPLED_TRAIN_FILE
    if split == "test":
        return SAMPLED_TEST_FILE
    raise ValueError(f"Unsupported split: {split!r}. Expected 'train' or 'test'.")


def features_split_file(split: str) -> Path:
    """Return path to extracted feature pickle file for the given split ('train' or 'test')."""
    if split == "train":
        return FEATURES_TRAIN_FILE
    if split == "test":
        return FEATURES_TEST_FILE
    raise ValueError(f"Unsupported split: {split!r}. Expected 'train' or 'test'.")


def ensure_output_dirs() -> None:
    """Create all output directories if they do not exist."""
    for d in (
        SAMPLED_TRAIN_FILE.parent,
        SAMPLED_TEST_FILE.parent,
        PROCESSED_DATA_DIR,
        METADATA_DIR,
        METRICS_DIR,
        PREDICTIONS_DIR,
        CONFUSION_DIR,
        ROC_DIR,
        FEATURE_ANALYSIS_DIR,
        DOMAIN_ANALYSIS_DIR,
        STATS_DIR,
        FIG_DIR,
        LOGS_DIR,
    ):
        d.mkdir(parents=True, exist_ok=True)
