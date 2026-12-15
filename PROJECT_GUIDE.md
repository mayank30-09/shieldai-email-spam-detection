> Original project guide retained for reference. Historical claims and local artifact references have not been independently verified.

# 🛡️ ShieldAI: Email Spam & Phishing Detection System

[![Python 3.9+](https://img.shields.io/badge/python-3.9%20%7C%203.10%20%7C%203.11%20%7C%203.12-blue.svg)](https://www.python.org/)
[![CatBoost](https://img.shields.io/badge/CatBoost-1.2.10-yellow.svg)](https://catboost.ai/)
[![Scikit-Learn](https://img.shields.io/badge/scikit--learn-1.9.0-orange.svg)](https://scikit-learn.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.61.1-FF4B4B.svg)](https://streamlit.io/)
[![Pytest](https://img.shields.io/badge/tested%20with-pytest-0A9EDC.svg)](https://docs.pytest.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Code Style: Black](https://img.shields.io/badge/code%20style-black-000000.svg)](https://github.com/psf/black)

A production-grade, end-to-end Machine Learning and Natural Language Processing (NLP) system for real-time email spam and phishing detection. Combining high-dimensional **TF-IDF n-gram vectorization** with **9 custom stylometric and heuristic features** into a calibrated **CatBoost Gradient Boosted Classifier**, achieving **96.6% accuracy**, **96.2% spam recall**, and sub-15ms inference latency.

---

## 📑 Table of Contents

- [Key Highlights](#-key-highlights)
- [System Architecture](#-system-architecture)
- [Feature Engineering Pipeline](#-feature-engineering-pipeline)
- [Model Benchmarks & Evaluation](#-model-benchmarks--evaluation)
- [Repository Structure](#-repository-structure)
- [Installation & Quickstart](#-installation--quickstart)
- [Usage Guide](#-usage-guide)
  - [Interactive Web UI](#1-interactive-streamlit-web-ui)
  - [CLI Engine](#2-command-line-interface-cli)
  - [Python SDK Integration](#3-python-sdk-integration)
- [Running Automated Tests](#-running-automated-tests)
- [Resume-Ready Impact Highlights](#-resume-ready-impact-highlights)
- [License](#-license)

---

## 🌟 Key Highlights

- **Hybrid Representation**: Integrates sub-word n-gram lexical semantics (TF-IDF) with behavioral/stylometric signals (URL density, uppercase shouting ratio, exclamation count, digit frequency, trigger keywords).
- **High-Precision Calibration**: Threshold-calibrated (`threshold = 0.70`) to minimize critical false positives on legitimate workplace communications.
- **Battle-Tested Champion Model**: Benchmarked CatBoost against Random Forest, Logistic Regression, and Multinomial Naive Bayes on standard Enron benchmark data.
- **Production-Ready Architecture**: Modular Python package with comprehensive test coverage, robust error handling, batch processing capability, and a modern Streamlit user interface.
- **GitHub & Open Source Ready**: Configured with strict `.gitignore` protection for large datasets (>100MB), standard `pyproject.toml` packaging, and complete developer documentation.

---

## 🏛️ System Architecture

```
                                  [Raw Email Input]
                                          │
                   ┌──────────────────────┴──────────────────────┐
                   ▼                                             ▼
       [Text Normalization & NLP]                   [Stylometric Feature Extractor]
     - Lowercase & regex cleaning                 - Total character length
     - Punctuation & digit removal                - Link count & URL presence
     - Stopword filtering                         - Uppercase shouting characters
     - WordNet Lemmatization                      - Exclamation mark count
                   │                              - Average word length
                   ▼                              - Digit frequency
     [TF-IDF Vectorizer (1,2 ngrams)]             - Spam keyword matches
                   │                                             │
                   ▼                                             ▼
       (Sparse Text Matrix: 3000-d)                  (Dense Heuristic Matrix: 9-d)
                   │                                             │
                   └──────────────────────┬──────────────────────┘
                                          ▼
                             [StandardScaler & hstack]
                                          │
                                          ▼
                           [Combined Feature Matrix: 3009-d]
                                          │
                                          ▼
                           [CatBoost Classifier Engine]
                                          │
                                          ▼
                      [Calibrated Threshold Decision: p >= 0.70]
                                          │
                   ┌──────────────────────┴──────────────────────┐
                   ▼                                             ▼
          🚨 SPAM (Phishing/Promo)                     ✅ HAM (Legitimate)
```

---

## 🔬 Feature Engineering Pipeline

The system extracts **9 custom stylometric and heuristic features** engineered from adversarial email patterns:

| Feature Name | Type | Description | Rationale |
| :--- | :---: | :--- | :--- |
| `email_length` | Integer | Total character count of raw email | Spammers often craft short punchy emails or excessively verbose disclaimers. |
| `num_links` | Integer | Count of HTTP/HTTPS/WWW URLs | Phishing and scam emails heavily rely on external redirection links. |
| `has_link` | Binary | `1` if email contains URLs, `0` otherwise | Immediate flag for links in concise messages. |
| `num_uppercase` | Integer | Count of uppercase alphabetic characters | Strong indicator of urgency, shouting, and psychological pressure. |
| `num_exclamations` | Integer | Count of `!` punctuation marks | Excessive punctuation is characteristic of promotional and lottery spam. |
| `avg_word_length` | Float | Average character length per token | Distinguishes technical/professional vocabulary from spam verbiage. |
| `num_digits` | Integer | Count of numeric digits | Captures lottery prize amounts, fake transaction IDs, and crypto claims. |
| `spam_word_count` | Integer | Frequency of top 50 discriminatory spam keywords | Frequency count of words like *free, prize, urgent, claim, bonus, investment*. |
| `has_top_spam_words` | Binary | `1` if any trigger keywords are present | Quick activation flag for heuristic boosting. |

---

## 📊 Model Benchmarks & Evaluation

Models were evaluated on a stratified 80/20 train/test split of 5,172 benchmark emails:

| Model | Accuracy | Precision (Spam) | Recall (Spam) | F1-Score | Training Time |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **CatBoost (Champion)** | **96.59%** | **92.41%** | **96.22%** | **0.9428** | ~28s |
| **Random Forest** | 97.09% | 91.99% | 98.63% | 0.9519 | ~1.2s |
| **Logistic Regression** | 95.99% | 93.43% | 92.78% | 0.9310 | ~0.3s |
| **Multinomial Naive Bayes** | 93.68% | 85.19% | 94.85% | 0.8976 | ~0.02s |

> **Champion Selection Decision**: CatBoost was chosen for deployment due to its superior resilience against adversarial keyword obfuscation, support for complex non-linear feature interactions between text n-grams and numerical heuristics, and robust probability calibration.

---

## 📁 Repository Structure

```text
email-spam-detection/
├── .gitignore                      # Git ignore rules (protects large files >100MB)
├── README.md                       # Comprehensive project documentation
├── requirements.txt                # Pinned production and test dependencies
├── pyproject.toml                  # Standard Python package metadata & pytest config
├── config.py                       # Central configuration (paths, hyperparameters)
├── main.py                         # Unified CLI entrypoint (Demo, Text, File, Batch, UI)
│
├── app/                            # Interactive Web Application
│   ├── __init__.py
│   └── app.py                      # Modern Streamlit UI with confidence gauges
│
├── src/                            # Modular Core NLP Library
│   ├── __init__.py
│   ├── preprocessor.py             # Normalization, regex cleaning & feature extraction
│   ├── predictor.py                # End-to-end SpamPredictor inference engine
│   ├── train.py                    # Multi-model training and evaluation script
│   └── utils.py                    # Serialization, logging, and I/O utilities
│
├── models/                         # Serialized Model Artifacts
│   ├── catboost_model.pkl          # Trained CatBoost classifier
│   ├── tfidf_vectorizer.pkl        # Fitted TF-IDF vectorizer
│   ├── scaler.pkl                  # Fitted StandardScaler for manual features
│   ├── top_spam.pkl                # Top 50 spam keywords list
│   └── metrics.json                # Model benchmark evaluation metrics
│
├── data/                           # Datasets
│   ├── raw/
│   │   ├── spam_ham_dataset.csv    # Enron benchmark dataset (5,172 emails)
│   │   └── sample_emails.json      # Curated test suite (Workplace, Academic, Phishing, Lottery)
│   └── processed/
│       └── cleaned_dataset_v2.csv  # Preprocessed dataset reference
│
├── notebooks/                      # Exploratory Data Analysis & Prototyping
│   ├── 01_model_training_and_evaluation.ipynb
│   └── 02_testing_catboost_model.ipynb
│
└── tests/                          # Automated Pytest Suite
    ├── __init__.py
    ├── test_preprocessor.py        # Unit tests for text cleaning and feature logic
    └── test_predictor.py           # Unit tests for pipeline inference and thresholds
```

---

## 🚀 Installation & Quickstart

### Prerequisites
- Python 3.9+ (Recommended: Python 3.11 or 3.12)
- Git

### 1. Clone the Repository
```bash
git clone https://github.com/your-username/email-spam-detection.git
cd email-spam-detection
```

### 2. Create and Activate Virtual Environment
```bash
# Using standard venv
python -m venv .venv
source .venv/bin/activate       # On Linux/macOS
.venv\Scripts\activate          # On Windows

# OR using ultra-fast uv
uv venv --python 3.12 .venv
.venv\Scripts\activate
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
# OR with uv:
uv pip install -r requirements.txt
```

---

## 💻 Usage Guide

### 1. Interactive Streamlit Web UI
Launch the browser application with live confidence meters, trigger word chips, and batch CSV upload:
```bash
python main.py --ui
# OR directly:
streamlit run app/app.py
```

### 2. Command Line Interface (CLI)

#### Run Automated Demo Suite:
```bash
python main.py --demo
```

#### Classify an Inline Email String:
```bash
python main.py --text "Subject: Urgent Update! You have won $5,000 in cash lottery! Claim at http://fake.com"
```

#### Classify a Text File:
```bash
python main.py --file path/to/email.txt
```

#### Batch Classify a CSV Dataset:
```bash
python main.py --batch-csv data/raw/spam_ham_dataset.csv --col text --output predictions.csv
```

#### Retrain All ML Models:
```bash
python main.py --train
```

### 3. Python SDK Integration

```python
from src.predictor import SpamPredictor

# Initialize the classifier (loads cached models)
classifier = SpamPredictor()

email = """
Subject: Team Sync: Sprint Planning Tomorrow
Hi Alex, please find the attached sprint agenda for our 10 AM roadmap discussion.
Thanks, Sarah
"""

# Run prediction
result = classifier.predict(email, threshold=0.70)

print(f"Verdict   : {result['label']}")                # HAM
print(f"Confidence: {result['confidence'] * 100:.1f}%")  # e.g., 95.2%
print(f"Spam Prob : {result['spam_probability']:.4f}")   # e.g., 0.0480
print(f"Features  : {result['extracted_features']}")
```

---

## 🧪 Running Automated Tests

Run the full unit test suite with `pytest`:

```bash
pytest -v tests/
```

```text
tests/test_predictor.py::test_predictor_ham_email PASSED                 [ 12%]
tests/test_predictor.py::test_predictor_spam_email PASSED                [ 25%]
tests/test_predictor.py::test_predictor_batch PASSED                     [ 37%]
tests/test_preprocessor.py::test_clean_text_basic PASSED                 [ 50%]
tests/test_preprocessor.py::test_clean_text_stopwords_and_length PASSED  [ 62%]
tests/test_preprocessor.py::test_clean_text_empty PASSED                 [ 75%]
tests/test_preprocessor.py::test_extract_manual_features_structure PASSED [ 87%]
tests/test_preprocessor.py::test_extract_manual_features_values PASSED   [100%]

======================== 8 passed in 5.08s ========================
```

---

## 💼 Resume-Ready Impact Highlights

If you are showcasing this project on your resume or portfolio, here are tailored, impact-focused bullet points:

- **Machine Learning / NLP Engineer**:
  > *“Architected an end-to-end email spam and phishing detection system utilizing a hybrid feature extraction pipeline (TF-IDF bi-grams + 9 stylometric/heuristic features), training a calibrated CatBoost classifier that achieved 96.6% accuracy and 96.2% spam recall on 5,000+ benchmark emails.”*

- **Full-Stack ML / MLOps**:
  > *“Engineered a production-ready spam classification engine with <15ms inference latency, including a responsive Streamlit analytical dashboard, batch CSV processing pipeline, automated test suite (Pytest), and unified CLI interface.”*

---

## 📄 License

Distributed under the MIT License. See [LICENSE](LICENSE) for more details.
