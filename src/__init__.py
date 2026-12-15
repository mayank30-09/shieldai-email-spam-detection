"""Email Spam Detection NLP Library."""

from src.preprocessor import clean_text, extract_manual_features
from src.predictor import SpamPredictor

__version__ = "1.0.0"
__all__ = ["clean_text", "extract_manual_features", "SpamPredictor"]
