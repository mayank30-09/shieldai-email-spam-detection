"""Configuration settings for Email Spam Detection."""

import os
from pathlib import Path

# Base Paths
SRC_DIR = Path(__file__).resolve().parent
ROOT_DIR = SRC_DIR.parent
MODELS_DIR = ROOT_DIR / "models"
DATA_DIR = ROOT_DIR / "data"
DATA_RAW_DIR = DATA_DIR / "raw"
DATA_PROCESSED_DIR = DATA_DIR / "processed"
APP_DIR = ROOT_DIR / "app"

# Model Artifact Paths
CATBOOST_MODEL_PATH = MODELS_DIR / "catboost_model.pkl"
TFIDF_VECTORIZER_PATH = MODELS_DIR / "tfidf_vectorizer.pkl"
SCALER_PATH = MODELS_DIR / "scaler.pkl"
TOP_SPAM_PATH = MODELS_DIR / "top_spam.pkl"
METRICS_PATH = MODELS_DIR / "metrics.json"

# Raw Data Paths
SPAM_HAM_DATASET_PATH = DATA_RAW_DIR / "spam_ham_dataset.csv"
SAMPLE_EMAILS_PATH = DATA_RAW_DIR / "sample_emails.json"

# Model Feature Definitions
MANUAL_FEATURE_NAMES = [
    "email_length",
    "num_links",
    "has_link",
    "num_uppercase",
    "num_exclamations",
    "avg_word_length",
    "num_digits",
    "spam_word_count",
    "has_top_spam_words",
]

# Classification Hyperparameters & Thresholds
DEFAULT_SPAM_THRESHOLD = 0.70  # Threshold tuned for high precision to minimize false positives
RANDOM_STATE = 42

# TF-IDF Configuration
TFIDF_MAX_FEATURES = 3000
TFIDF_NGRAM_RANGE = (1, 2)

# NLTK Dependencies
NLTK_RESOURCES = ["stopwords", "wordnet", "omw-1.4"]
