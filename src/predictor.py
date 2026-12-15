"""Production-grade Spam Classifier Inference Engine."""

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union
import numpy as np
import pandas as pd
from scipy.sparse import hstack

try:
    from .config import (
        CATBOOST_MODEL_PATH,
        DEFAULT_SPAM_THRESHOLD,
        SCALER_PATH,
        TFIDF_VECTORIZER_PATH,
        TOP_SPAM_PATH,
    )
    from .preprocessor import clean_text, extract_manual_features
    from .utils import load_pickle, logger
except (ImportError, ValueError):
    try:
        from src.config import (
            CATBOOST_MODEL_PATH,
            DEFAULT_SPAM_THRESHOLD,
            SCALER_PATH,
            TFIDF_VECTORIZER_PATH,
            TOP_SPAM_PATH,
        )
        from src.preprocessor import clean_text, extract_manual_features
        from src.utils import load_pickle, logger
    except (ImportError, ValueError):
        from config import (  # type: ignore
            CATBOOST_MODEL_PATH,
            DEFAULT_SPAM_THRESHOLD,
            SCALER_PATH,
            TFIDF_VECTORIZER_PATH,
            TOP_SPAM_PATH,
        )
        from preprocessor import clean_text, extract_manual_features  # type: ignore
        from utils import load_pickle, logger  # type: ignore


class SpamPredictor:
    """End-to-end Inference Pipeline for Email Spam Classification."""

    def __init__(
        self,
        model_path: Optional[Union[str, Path]] = None,
        vectorizer_path: Optional[Union[str, Path]] = None,
        scaler_path: Optional[Union[str, Path]] = None,
        top_spam_path: Optional[Union[str, Path]] = None,
    ) -> None:
        """Initialize and load serialized pipeline artifacts.

        Args:
            model_path: Optional custom path to CatBoost classifier.
            vectorizer_path: Optional custom path to TF-IDF vectorizer.
            scaler_path: Optional custom path to StandardScaler.
            top_spam_path: Optional custom path to top spam keywords.
        """
        self.model = load_pickle(model_path or CATBOOST_MODEL_PATH)
        self.vectorizer = load_pickle(vectorizer_path or TFIDF_VECTORIZER_PATH)
        self.scaler = load_pickle(scaler_path or SCALER_PATH)
        self.top_spam = load_pickle(top_spam_path or TOP_SPAM_PATH)
        logger.info("SpamPredictor initialized successfully with all model artifacts.")

    def predict(
        self,
        email: str,
        threshold: float = DEFAULT_SPAM_THRESHOLD
    ) -> Dict[str, Any]:
        """Perform spam classification on a single email text.

        Args:
            email: Raw email text string.
            threshold: Probability threshold above which an email is classified as SPAM.

        Returns:
            Dictionary containing prediction label, probabilities, confidence,
            cleaned text, extracted features, and matched trigger keywords.
        """
        cleaned = clean_text(email)
        tfidf_features = self.vectorizer.transform([cleaned])

        manual_features_df = extract_manual_features(
            email=email,
            cleaned_email=cleaned,
            top_spam=self.top_spam
        )
        manual_scaled = self.scaler.transform(manual_features_df.values)

        final_features = hstack((tfidf_features, manual_scaled))
        probabilities = self.model.predict_proba(final_features)[0]

        ham_prob = float(probabilities[0])
        spam_prob = float(probabilities[1])

        is_spam = spam_prob >= threshold
        label = "SPAM" if is_spam else "HAM"
        confidence = spam_prob if is_spam else ham_prob

        # Find triggered spam keywords
        detected_keywords = []
        if self.top_spam:
            cleaned_words = set(cleaned.split())
            detected_keywords = [
                word for word in self.top_spam if word in cleaned_words or word in cleaned
            ]

        return {
            "label": label,
            "is_spam": is_spam,
            "spam_probability": round(spam_prob, 4),
            "ham_probability": round(ham_prob, 4),
            "confidence": round(confidence, 4),
            "threshold_used": threshold,
            "cleaned_text": cleaned,
            "extracted_features": manual_features_df.iloc[0].to_dict(),
            "detected_keywords": detected_keywords,
        }

    def predict_batch(
        self,
        emails: List[str],
        threshold: float = DEFAULT_SPAM_THRESHOLD
    ) -> pd.DataFrame:
        """Classify a batch of email texts.

        Args:
            emails: List of raw email strings.
            threshold: Decision threshold for SPAM classification.

        Returns:
            pandas DataFrame containing classification results and probabilities.
        """
        results = [self.predict(email, threshold=threshold) for email in emails]
        records = []
        for email, res in zip(emails, results):
            row = {
                "raw_email": email[:150] + "..." if len(email) > 150 else email,
                "label": res["label"],
                "spam_probability": res["spam_probability"],
                "ham_probability": res["ham_probability"],
                "confidence": res["confidence"],
                "detected_keywords": ", ".join(res["detected_keywords"]) if res["detected_keywords"] else "None",
            }
            # Add extracted features
            row.update(res["extracted_features"])
            records.append(row)

        return pd.DataFrame(records)
