"""Main CLI Entrypoint for Email Spam & Phishing Detection."""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

# Configure UTF-8 stdout if supported on Windows
if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

import pandas as pd

from config import DEFAULT_SPAM_THRESHOLD, ROOT_DIR, SAMPLE_EMAILS_PATH
from src.predictor import SpamPredictor
from src.utils import logger


def run_demo(threshold: float = DEFAULT_SPAM_THRESHOLD) -> None:
    """Run interactive demonstration on curated sample emails."""
    print("\n" + "=" * 70)
    print(" [SHIELD-AI] EMAIL SPAM & PHISHING DETECTION - DEMO RUN")
    print("=" * 70)

    if not SAMPLE_EMAILS_PATH.exists():
        logger.error(f"Sample emails file not found at: {SAMPLE_EMAILS_PATH}")
        return

    with open(SAMPLE_EMAILS_PATH, "r", encoding="utf-8") as f:
        samples = json.load(f)

    predictor = SpamPredictor()

    correct_count = 0
    for sample in samples:
        email_content = f"Subject: {sample.get('subject', '')}\n\n{sample.get('body', '')}"
        result = predictor.predict(email_content, threshold=threshold)

        expected = sample.get("expected", "UNKNOWN")
        is_correct = result["label"] == expected
        if is_correct:
            correct_count += 1

        verdict_tag = "[SPAM]" if result["is_spam"] else "[HAM]"
        match_tag = "[MATCH]" if is_correct else "[MISMATCH]"

        print(f"\n[{sample.get('id', '#')}] Category: {sample.get('category', 'Email')}")
        print(f"    Subject   : {sample.get('subject', '')}")
        print(f"    Expected  : {expected} | Predicted: {verdict_tag} {result['label']} {match_tag}")
        print(f"    Confidence: {result['confidence']*100:.2f}% (Spam Prob: {result['spam_probability']:.4f} | Ham Prob: {result['ham_probability']:.4f})")
        if result["detected_keywords"]:
            print(f"    Trigger Words: {', '.join(result['detected_keywords'])}")

        feats = result["extracted_features"]
        print(f"    Key Features : Length={int(feats['email_length'])}, Links={int(feats['num_links'])}, Uppercase={int(feats['num_uppercase'])}, Exclamations={int(feats['num_exclamations'])}")

    accuracy_pct = (correct_count / len(samples)) * 100
    print("\n" + "-" * 70)
    print(f"Demo Summary: {correct_count}/{len(samples)} correct classifications ({accuracy_pct:.1f}% accuracy on sample suite)")
    print("=" * 70 + "\n")


def predict_text(text: str, threshold: float = DEFAULT_SPAM_THRESHOLD) -> None:
    """Classify a single email text and print the result."""
    predictor = SpamPredictor()
    result = predictor.predict(text, threshold=threshold)

    print("\n" + "=" * 60)
    print("PREDICTION RESULT")
    print("=" * 60)
    print(f"Verdict        : {'[SPAM] High Risk' if result['is_spam'] else '[HAM] Legitimate Email'}")
    print(f"Confidence     : {result['confidence']*100:.2f}%")
    print(f"Spam Prob      : {result['spam_probability']:.4f}")
    print(f"Ham Prob       : {result['ham_probability']:.4f}")
    print(f"Trigger Words  : {', '.join(result['detected_keywords']) if result['detected_keywords'] else 'None'}")
    print("\nExtracted Features:")
    for k, v in result["extracted_features"].items():
        print(f"  - {k}: {v}")
    print("=" * 60 + "\n")


def predict_file(file_path: str, threshold: float = DEFAULT_SPAM_THRESHOLD) -> None:
    """Classify email content read from a text file."""
    path = Path(file_path)
    if not path.exists():
        logger.error(f"File not found: {file_path}")
        return
    text = path.read_text(encoding="utf-8", errors="ignore")
    predict_text(text, threshold=threshold)


def predict_csv(
    csv_path: str,
    text_column: str = "text",
    output_path: str = "predictions_output.csv",
    threshold: float = DEFAULT_SPAM_THRESHOLD,
) -> None:
    """Batch classify a CSV dataset."""
    path = Path(csv_path)
    if not path.exists():
        logger.error(f"CSV file not found: {csv_path}")
        return

    df = pd.read_csv(path)
    if text_column not in df.columns:
        # Fallback to first text column
        text_cols = [c for c in df.columns if df[c].dtype == object]
        if not text_cols:
            logger.error("No valid text columns found in CSV.")
            return
        text_column = text_cols[0]
        logger.warning(f"Column '{text_column}' selected as text column.")

    logger.info(f"Classifying {len(df)} emails from '{csv_path}'...")
    predictor = SpamPredictor()
    results_df = predictor.predict_batch(df[text_column].astype(str).tolist(), threshold=threshold)

    out_df = df.copy()
    out_df["Predicted_Label"] = results_df["label"]
    out_df["Spam_Probability"] = results_df["spam_probability"]
    out_df["Ham_Probability"] = results_df["ham_probability"]
    out_df["Confidence"] = results_df["confidence"]
    out_df["Trigger_Keywords"] = results_df["detected_keywords"]

    out_df.to_csv(output_path, index=False)
    logger.info(f"Saved {len(out_df)} predictions to '{output_path}'.")

    spam_cnt = (out_df["Predicted_Label"] == "SPAM").sum()
    ham_cnt = (out_df["Predicted_Label"] == "HAM").sum()
    print(f"\nBatch Classification Summary: {len(out_df)} emails processed.")
    print(f"  - Spam : {spam_cnt} ({(spam_cnt/len(out_df))*100:.1f}%)")
    print(f"  - Ham  : {ham_cnt} ({(ham_cnt/len(out_df))*100:.1f}%)")
    print(f"Results written to: {output_path}\n")


def launch_ui() -> None:
    """Launch Streamlit web application."""
    app_file = ROOT_DIR / "app" / "app.py"
    logger.info(f"Launching Streamlit app at {app_file}...")
    subprocess.run(["streamlit", "run", str(app_file)])


def main():
    parser = argparse.ArgumentParser(
        description="Email Spam & Phishing Detection CLI Engine",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python main.py --demo
  python main.py --text "Claim your $5,000 lottery cash prize now!"
  python main.py --file sample_email.txt
  python main.py --batch-csv data/raw/spam_ham_dataset.csv --output results.csv
  python main.py --train
  python main.py --ui
        """
    )
    parser.add_argument("--demo", action="store_true", help="Run interactive demo on curated sample emails")
    parser.add_argument("--text", type=str, help="Raw email text to classify")
    parser.add_argument("--file", type=str, help="Path to text file containing email content")
    parser.add_argument("--batch-csv", type=str, help="Path to CSV dataset for batch classification")
    parser.add_argument("--col", type=str, default="text", help="Text column name for batch CSV")
    parser.add_argument("--output", type=str, default="predictions_output.csv", help="Output file path for batch CSV")
    parser.add_argument("--threshold", type=float, default=DEFAULT_SPAM_THRESHOLD, help=f"Spam probability threshold (default: {DEFAULT_SPAM_THRESHOLD})")
    parser.add_argument("--train", action="store_true", help="Retrain all ML models and update metrics")
    parser.add_argument("--ui", action="store_true", help="Launch interactive Streamlit Web UI")

    args = parser.parse_args()

    if args.demo:
        run_demo(threshold=args.threshold)
    elif args.text:
        predict_text(args.text, threshold=args.threshold)
    elif args.file:
        predict_file(args.file, threshold=args.threshold)
    elif args.batch_csv:
        predict_csv(args.batch_csv, text_column=args.col, output_path=args.output, threshold=args.threshold)
    elif args.train:
        from src.train import train_and_evaluate
        train_and_evaluate()
    elif args.ui:
        launch_ui()
    else:
        # Default behavior if no flags: show demo
        run_demo(threshold=args.threshold)


if __name__ == "__main__":
    main()
