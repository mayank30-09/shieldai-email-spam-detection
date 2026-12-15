"""Unit tests for the SpamPredictor inference engine."""

import pytest

from src.predictor import SpamPredictor


@pytest.fixture(scope="module")
def predictor():
    """Load SpamPredictor instance once for testing."""
    return SpamPredictor()


def test_predictor_ham_email(predictor):
    """Test classification on a realistic legitimate email."""
    email = """
    Subject: Project Status Update & Team Meeting
    Hi John,
    Please review the attached quarterly metrics report before our 2 PM sprint call.
    Thanks,
    Sarah
    """
    result = predictor.predict(email)
    assert isinstance(result, dict)
    assert result["label"] == "HAM"
    assert result["is_spam"] is False
    assert result["ham_probability"] > 0.5
    assert result["spam_probability"] < 0.5
    assert 0.0 <= result["confidence"] <= 1.0


def test_predictor_spam_email(predictor):
    """Test classification on a blatant spam / prize phishing email."""
    email = """
    Subject: CONGRATULATIONS! You won 5 million dollars in international lottery! Free money offer!
    Dear winner, click here http://claim-cash-prize.net now to claim your free investment fortune!
    """
    result = predictor.predict(email)
    assert isinstance(result, dict)
    assert result["label"] == "SPAM"
    assert result["is_spam"] is True
    assert result["spam_probability"] >= 0.70
    assert len(result["detected_keywords"]) > 0
    assert any(k in result["detected_keywords"] for k in ["million", "money", "free", "click", "investment", "offer"])


def test_predictor_batch(predictor):
    """Test batch classification."""
    emails = [
        "Let's schedule lunch tomorrow at noon.",
        "Buy cheap Viagra, Rolex, and discount software at http://fake.com now! Click free money offer!",
    ]
    df = predictor.predict_batch(emails)
    assert len(df) == 2
    assert "label" in df.columns
    assert "spam_probability" in df.columns
    assert df.iloc[0]["label"] == "HAM"
    assert df.iloc[1]["label"] == "SPAM"
