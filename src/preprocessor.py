"""Text Preprocessing and Feature Extraction for Email Spam Detection."""

import re
from typing import List, Optional, Set, Union
import pandas as pd
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

try:
    from .config import MANUAL_FEATURE_NAMES
    from .utils import logger
except (ImportError, ValueError):
    try:
        from src.config import MANUAL_FEATURE_NAMES
        from src.utils import logger
    except (ImportError, ValueError):
        from config import MANUAL_FEATURE_NAMES  # type: ignore
        from utils import logger  # type: ignore

# Fast fallback english stopwords
DEFAULT_STOP_WORDS = {
    "i", "me", "my", "myself", "we", "our", "ours", "ourselves", "you", "your", "yours",
    "yourself", "yourselves", "he", "him", "his", "himself", "she", "her", "hers", "herself",
    "it", "its", "itself", "they", "them", "their", "theirs", "themselves", "what", "which",
    "who", "whom", "this", "that", "these", "those", "am", "is", "are", "was", "were", "be",
    "been", "being", "have", "has", "had", "having", "do", "does", "did", "doing", "a", "an",
    "the", "and", "but", "if", "or", "because", "as", "until", "while", "of", "at", "by",
    "for", "with", "about", "against", "between", "into", "through", "during", "before", "after",
    "above", "below", "to", "from", "up", "down", "in", "out", "on", "off", "over", "under",
    "again", "further", "then", "once", "here", "there", "when", "where", "why", "how", "all",
    "any", "both", "each", "few", "more", "most", "other", "some", "such", "no", "nor", "not",
    "only", "own", "same", "so", "than", "too", "very", "s", "t", "can", "will", "just", "don",
    "should", "now"
}

try:
    STOP_WORDS: Set[str] = set(stopwords.words("english"))
except Exception:
    STOP_WORDS = DEFAULT_STOP_WORDS

try:
    LEMMATIZER = WordNetLemmatizer()
    # Test lemmatizer to verify local data is accessible
    _ = LEMMATIZER.lemmatize("testing")
except Exception:
    class DummyLemmatizer:
        def lemmatize(self, word: str) -> str:
            return word
    LEMMATIZER = DummyLemmatizer()


def clean_text(text: str) -> str:
    """Clean and normalize raw email text for TF-IDF vectorization.

    Steps:
      1. Lowercase text.
      2. Strip 'subject' keyword.
      3. Replace non-alphanumeric characters with spaces.
      4. Remove numeric digits.
      5. Collapse consecutive whitespaces.
      6. Remove english stopwords and words with length <= 2.
      7. Lemmatize words using WordNetLemmatizer.

    Args:
        text: Raw email text string.

    Returns:
        Cleaned, lemmatized text representation.
    """
    if not isinstance(text, str) or not text.strip():
        return ""

    text = text.lower()
    text = text.replace("subject", "")
    text = re.sub(r"\W", " ", text)
    text = re.sub(r"\d+", "", text)
    text = re.sub(r"\s+", " ", text).strip()

    words = text.split()
    words = [
        word for word in words
        if word not in STOP_WORDS
        and len(word) > 2
        and word.isalpha()
    ]
    words = [LEMMATIZER.lemmatize(word) for word in words]

    return " ".join(words)


def extract_manual_features(
    email: str,
    cleaned_email: str,
    top_spam: Optional[Union[List[str], Set[str]]] = None
) -> pd.DataFrame:
    """Extract heuristic, structural, and stylometric features from email.

    Extracted Features:
      - email_length: Character count of raw text.
      - num_links: Count of HTTP/HTTPS and www URLs.
      - has_link: Binary flag (1 if links exist, 0 otherwise).
      - num_uppercase: Count of uppercase characters (urgency/shouting indicator).
      - num_exclamations: Count of '!' exclamation marks.
      - avg_word_length: Average character length of tokens in cleaned text.
      - num_digits: Count of numeric digits in raw email.
      - spam_word_count: Number of high-frequency spam keywords detected.
      - has_top_spam_words: Binary flag (1 if spam words exist, 0 otherwise).

    Args:
        email: Raw email text string.
        cleaned_email: Cleaned, lemmatized email text string.
        top_spam: Optional collection of top spam indicator words.

    Returns:
        A pandas DataFrame with a single row containing the 9 feature values.
    """
    if not isinstance(email, str):
        email = ""
    if not isinstance(cleaned_email, str):
        cleaned_email = ""

    words = cleaned_email.split()

    email_length = len(email)
    num_links = len(re.findall(r"https?://\S+|www\.\S+", email))
    has_link = int(num_links > 0)

    num_uppercase = sum(1 for c in email if c.isupper())
    num_exclamations = email.count("!")
    num_digits = sum(1 for c in email if c.isdigit())

    avg_word_length = sum(len(word) for word in words) / max(len(words), 1)

    if top_spam:
        spam_word_count = sum(1 for word in top_spam if word in cleaned_email)
    else:
        spam_word_count = 0

    has_top_spam_words = int(spam_word_count > 0)

    return pd.DataFrame(
        [[
            email_length,
            num_links,
            has_link,
            num_uppercase,
            num_exclamations,
            avg_word_length,
            num_digits,
            spam_word_count,
            has_top_spam_words,
        ]],
        columns=MANUAL_FEATURE_NAMES,
    )
