"""Reproducible Training and Model Evaluation Pipeline."""

import argparse
import time
from collections import Counter
from typing import Dict, List, Tuple

import joblib
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from scipy.sparse import hstack, csr_matrix
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.preprocessing import StandardScaler

try:
    from .config import (
        CATBOOST_MODEL_PATH,
        MANUAL_FEATURE_NAMES,
        METRICS_PATH,
        RANDOM_STATE,
        SCALER_PATH,
        SPAM_HAM_DATASET_PATH,
        TFIDF_MAX_FEATURES,
        TFIDF_NGRAM_RANGE,
        TFIDF_VECTORIZER_PATH,
        TOP_SPAM_PATH,
    )
    from .preprocessor import clean_text, extract_manual_features
    from .utils import logger, save_json, save_pickle
except (ImportError, ValueError):
    try:
        from src.config import (
            CATBOOST_MODEL_PATH,
            MANUAL_FEATURE_NAMES,
            METRICS_PATH,
            RANDOM_STATE,
            SCALER_PATH,
            SPAM_HAM_DATASET_PATH,
            TFIDF_MAX_FEATURES,
            TFIDF_NGRAM_RANGE,
            TFIDF_VECTORIZER_PATH,
            TOP_SPAM_PATH,
        )
        from src.preprocessor import clean_text, extract_manual_features
        from src.utils import logger, save_json, save_pickle
    except (ImportError, ValueError):
        from config import (  # type: ignore
            CATBOOST_MODEL_PATH,
            MANUAL_FEATURE_NAMES,
            METRICS_PATH,
            RANDOM_STATE,
            SCALER_PATH,
            SPAM_HAM_DATASET_PATH,
            TFIDF_MAX_FEATURES,
            TFIDF_NGRAM_RANGE,
            TFIDF_VECTORIZER_PATH,
            TOP_SPAM_PATH,
        )
        from preprocessor import clean_text, extract_manual_features  # type: ignore
        from utils import logger, save_json, save_pickle  # type: ignore


def compute_top_spam_words(
    df: pd.DataFrame,
    text_col: str = "cleaned_text",
    label_col: str = "label",
    top_n: int = 50,
) -> List[str]:
    """Identify top discriminatory spam keywords in training data."""
    spam_texts = df[df[label_col].isin(["spam", 1])][text_col].dropna()
    ham_texts = df[df[label_col].isin(["ham", 0])][text_col].dropna()

    spam_words = " ".join(spam_texts).split()
    ham_words = " ".join(ham_texts).split()

    spam_counter = Counter(spam_words)
    ham_counter = Counter(ham_words)

    # Filter words with significantly higher presence in spam than ham
    spam_keywords = []
    for word, count in spam_counter.most_common(200):
        if count > 10 and count > (ham_counter.get(word, 0) * 1.5):
            spam_keywords.append(word)
        if len(spam_keywords) >= top_n:
            break

    logger.info(f"Extracted {len(spam_keywords)} discriminatory top spam keywords.")
    return spam_keywords


def train_and_evaluate(
    data_path: str = str(SPAM_HAM_DATASET_PATH),
    test_size: float = 0.20,
    random_state: int = RANDOM_STATE,
) -> Dict[str, Dict[str, float]]:
    """Run full preprocessing, feature engineering, multi-model benchmarking, and export artifacts."""
    logger.info(f"Loading raw dataset from {data_path}...")
    df = pd.read_csv(data_path)

    # Standardize column names
    if "text" in df.columns:
        text_column = "text"
    elif "email" in df.columns:
        text_column = "email"
    else:
        text_column = df.columns[0]

    if "label_num" in df.columns:
        df["target"] = df["label_num"].astype(int)
    elif "label" in df.columns:
        df["target"] = df["label"].map(lambda x: 1 if str(x).lower().strip() == "spam" else 0)
    else:
        raise ValueError("Dataset missing 'label' or 'label_num' column.")

    logger.info(f"Dataset shape: {df.shape}. Class distribution: {df['target'].value_counts().to_dict()}")

    # 1. Clean Text
    logger.info("Cleaning raw email texts...")
    df["cleaned_text"] = df[text_column].astype(str).apply(clean_text)

    # 2. Extract Top Spam Keywords
    top_spam_words = compute_top_spam_words(df, text_col="cleaned_text", label_col="target")

    # 3. Extract Stylometric & Heuristic Features
    logger.info("Extracting manual heuristic features...")
    manual_features_list = []
    for raw, cleaned in zip(df[text_column].astype(str), df["cleaned_text"]):
        feat_df = extract_manual_features(raw, cleaned, top_spam=top_spam_words)
        manual_features_list.append(feat_df.iloc[0].values)

    manual_features_array = np.array(manual_features_list)

    # 4. Train / Test Split
    target_array = np.array(df["target"].tolist(), dtype=int)
    X_train_text, X_test_text, X_train_man, X_test_man, y_train, y_test = train_test_split(
        df["cleaned_text"],
        manual_features_array,
        target_array,
        test_size=test_size,
        random_state=random_state,
        stratify=target_array,
    )

    # 5. Fit Vectorizer and Scaler on Train Set
    logger.info(f"Fitting TF-IDF Vectorizer (max_features={TFIDF_MAX_FEATURES})...")
    vectorizer = TfidfVectorizer(max_features=TFIDF_MAX_FEATURES, ngram_range=TFIDF_NGRAM_RANGE)
    X_train_tfidf = vectorizer.fit_transform(X_train_text)
    X_test_tfidf = vectorizer.transform(X_test_text)

    logger.info("Fitting StandardScaler on manual features...")
    scaler = StandardScaler()
    X_train_man_scaled = scaler.fit_transform(X_train_man)
    X_test_man_scaled = scaler.transform(X_test_man)

    # 6. Combine Features
    X_train_combined = hstack((X_train_tfidf, X_train_man_scaled)).tocsr()
    X_test_combined = hstack((X_test_tfidf, X_test_man_scaled)).tocsr()

    logger.info(f"Final training feature matrix shape: {X_train_combined.shape}")

    # 7. Model Benchmarks
    models = {
        "Naive Bayes": MultinomialNB(),
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=random_state),
        "Random Forest": RandomForestClassifier(n_estimators=100, random_state=random_state, n_jobs=-1),
        "CatBoost": CatBoostClassifier(iterations=1000, learning_rate=0.1, depth=6, random_state=random_state, verbose=0),
    }

    benchmark_results = {}
    fitted_models = {}

    for name, model in models.items():
        logger.info(f"Training {name}...")
        start_time = time.time()
        # For Naive Bayes, use only TF-IDF (positive features)
        if name == "Naive Bayes":
            model.fit(X_train_tfidf, y_train)
            y_pred = model.predict(X_test_tfidf)
        else:
            model.fit(X_train_combined, y_train)
            y_pred = model.predict(X_test_combined)

        elapsed = round(float(time.time() - start_time), 2)
        acc = round(float(accuracy_score(y_test, y_pred)), 4)
        prec = round(float(precision_score(y_test, y_pred)), 4)
        rec = round(float(recall_score(y_test, y_pred)), 4)
        f1 = round(float(f1_score(y_test, y_pred)), 4)

        cm = confusion_matrix(y_test, y_pred).tolist()

        logger.info(f"[{name}] Accuracy: {acc:.4f} | Precision: {prec:.4f} | Recall: {rec:.4f} | F1: {f1:.4f} ({elapsed}s)")
        benchmark_results[name] = {
            "accuracy": acc,
            "precision": prec,
            "recall": rec,
            "f1_score": f1,
            "training_time_seconds": elapsed,
            "confusion_matrix": cm,
        }
        fitted_models[name] = model

    # 8. Save Champion Model & Artifacts
    champion_model = fitted_models["CatBoost"]
    save_pickle(champion_model, CATBOOST_MODEL_PATH)
    save_pickle(vectorizer, TFIDF_VECTORIZER_PATH)
    save_pickle(scaler, SCALER_PATH)
    save_pickle(top_spam_words, TOP_SPAM_PATH)
    save_json(benchmark_results, METRICS_PATH)

    logger.info("All model artifacts and benchmark metrics serialized successfully.")
    return benchmark_results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train Email Spam Detection Models")
    parser.add_argument("--data", type=str, default=str(SPAM_HAM_DATASET_PATH), help="Path to raw dataset")
    args = parser.parse_args()

    results = train_and_evaluate(data_path=args.data)
    print("\n" + "=" * 60)
    print("MODEL BENCHMARK RESULTS")
    print("=" * 60)
    summary_df = pd.DataFrame(results).T[["accuracy", "precision", "recall", "f1_score", "training_time_seconds"]]
    print(summary_df.to_string())
    print("=" * 60)
