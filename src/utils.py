"""Utility functions for logging, model loading, and artifact persistence."""

import json
import logging
from pathlib import Path
from typing import Any, Dict, Optional, Union

import joblib

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("EmailSpamDetection")


def load_pickle(file_path: Union[str, Path]) -> Any:
    """Safely load a serialized pickle artifact.

    Args:
        file_path: Path or string path to the pickle file.

    Returns:
        The deserialized Python object.

    Raises:
        FileNotFoundError: If the file does not exist.
    """
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"Model artifact not found at: {path}")
    logger.debug(f"Loading artifact from {path}")
    return joblib.load(path)


def save_pickle(obj: Any, file_path: Union[str, Path]) -> None:
    """Save an object as a serialized pickle file.

    Args:
        obj: Python object to serialize.
        file_path: Target destination path or string.
    """
    path = Path(file_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(obj, path)
    logger.info(f"Saved artifact to {path}")


def load_json(file_path: Union[str, Path]) -> Dict[str, Any]:
    """Load JSON metadata or metrics.

    Args:
        file_path: Path or string path to the JSON file.

    Returns:
        Parsed dictionary data.
    """
    path = Path(file_path)
    if not path.exists():
        return {}
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_json(data: Dict[str, Any], file_path: Union[str, Path]) -> None:
    """Save dictionary data to a formatted JSON file.

    Args:
        data: Dictionary data.
        file_path: Target destination path or string.
    """
    path = Path(file_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
    logger.info(f"Saved JSON data to {path}")
