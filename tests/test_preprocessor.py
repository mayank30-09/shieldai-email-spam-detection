"""Unit tests for text preprocessing and feature extraction."""

import pandas as pd
import pytest

from config import MANUAL_FEATURE_NAMES
from src.preprocessor import clean_text, extract_manual_features


def test_clean_text_basic():
    """Test basic cleaning logic: lowercasing, punctuation, subject removal."""
    raw = "Subject: Hello WORLD! Please check http://example.com/report123."
    cleaned = clean_text(raw)
    assert isinstance(cleaned, str)
    assert "subject" not in cleaned
    assert "world" in cleaned
    assert "123" not in cleaned
    assert "!" not in cleaned


def test_clean_text_stopwords_and_length():
    """Test that common stopwords and short words are filtered."""
    raw = "This is a simple test of an email message"
    cleaned = clean_text(raw)
    words = cleaned.split()
    assert "is" not in words
    assert "a" not in words
    assert "an" not in words
    assert "simple" in words
    assert "test" in words
    assert "message" in words


def test_clean_text_empty():
    """Test handling of empty or None inputs."""
    assert clean_text("") == ""
    assert clean_text("   ") == ""
    assert clean_text(None) == ""


def test_extract_manual_features_structure():
    """Test that feature extraction returns a dataframe with correct schema."""
    raw = "URGENT: Click here http://phishing.com to win $1000 NOW!!!"
    cleaned = clean_text(raw)
    top_spam = ["urgent", "win", "click", "now"]

    df = extract_manual_features(raw, cleaned, top_spam=top_spam)

    assert isinstance(df, pd.DataFrame)
    assert df.shape == (1, len(MANUAL_FEATURE_NAMES))
    assert list(df.columns) == MANUAL_FEATURE_NAMES


def test_extract_manual_features_values():
    """Test numerical feature calculations."""
    raw = "Hello! Check http://test.com and http://other.com for 50% discount!!!"
    cleaned = clean_text(raw)
    top_spam = ["discount", "check"]

    df = extract_manual_features(raw, cleaned, top_spam=top_spam)
    row = df.iloc[0]

    assert row["num_links"] == 2
    assert row["has_link"] == 1
    assert row["num_exclamations"] == 4  # 1 from 'Hello!' + 3 from '!!!'
    assert row["num_digits"] == 2  # '50'
    assert row["spam_word_count"] >= 1
    assert row["has_top_spam_words"] == 1
