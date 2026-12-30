"""
CyberGuard-AI final unseen-keyword evaluation.

This is the reportable diagnostic for the production feature design:
    Binary word unigrams/bigrams + binary character n-grams (2-4)
    Logistic Regression, C=1.0, random_state=42, threshold=0.50.

The model is fitted ONLY on the 1,388 training keywords and tested on the
348 completely held-out keywords. No production files are modified.
"""

from pathlib import Path
import re

import pandas as pd
from scipy.sparse import hstack
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
)
from sklearn.model_selection import train_test_split


PROJECT_DIR = Path(__file__).resolve().parents[1]
DATA_FILE = (
    PROJECT_DIR / "data" / "social_media_cyberbullying"
    / "training_keyword.csv"
)

RANDOM_STATE = 42
THRESHOLD = 0.50


def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"http\S+|www\S+", " ", text)
    text = re.sub(r"[^a-zA-Z\s]", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def main():
    df = pd.read_csv(DATA_FILE)
    df = df.dropna(
        subset=["keyword", "binary_label"]
    ).copy()

    df["cleaned_text"] = (
        df["keyword"].astype(str).map(clean_text)
    )
    df["label"] = df["binary_label"].astype(int)

    df = df[
        df["cleaned_text"].str.len() > 0
    ].drop_duplicates(
        "cleaned_text"
    ).reset_index(drop=True)

    if len(df) != 1736:
        raise RuntimeError(
            f"Expected 1736 cleaned rows, found {len(df)}"
        )

    train_df, holdout_df = train_test_split(
        df,
        test_size=0.20,
        random_state=RANDOM_STATE,
        stratify=df["label"],
    )

    if len(train_df) != 1388 or len(holdout_df) != 348:
        raise RuntimeError(
            "Unexpected split: expected 1388 training and 348 holdout rows."
        )

    overlap = set(train_df["cleaned_text"]).intersection(
        set(holdout_df["cleaned_text"])
    )
    if overlap:
        raise RuntimeError(
            f"Exact keyword overlap detected: {len(overlap)}"
        )

    # Match the production keyword-only weighting exactly: every training
    # keyword is repeated twice, uniformly for both classes.
    train_model_df = pd.concat(
        [train_df, train_df],
        ignore_index=True,
    )

    # Match the production training representation exactly.
    word_vectorizer = CountVectorizer(
        binary=True,
        stop_words=None,
        ngram_range=(1, 2),
        max_features=30_000,
        min_df=1,
    )

    char_vectorizer = CountVectorizer(
        binary=True,
        analyzer="char",
        ngram_range=(2, 4),
        max_features=30_000,
        min_df=1,
    )

    word_train = word_vectorizer.fit_transform(
        train_model_df["cleaned_text"]
    )
    char_train = char_vectorizer.fit_transform(
        train_model_df["cleaned_text"]
    )

    model = LogisticRegression(
        max_iter=1500,
        solver="liblinear",
        class_weight=None,
        C=1.0,
        random_state=RANDOM_STATE,
    )

    model.fit(
        hstack([word_train, char_train]),
        train_model_df["label"],
    )

    word_test = word_vectorizer.transform(
        holdout_df["cleaned_text"]
    )
    char_test = char_vectorizer.transform(
        holdout_df["cleaned_text"]
    )

    probabilities = model.predict_proba(
        hstack([word_test, char_test])
    )[:, list(model.classes_).index(1)]

    predictions = (
        probabilities >= THRESHOLD
    ).astype(int)

    print("=== CYBERGUARD FINAL UNSEEN-KEYWORD EVALUATION ===")
    print()
    print("PASS: cleaned rows = 1736")
    print("PASS: training rows = 1388")
    print("PASS: unseen holdout = 348")
    print("PASS: exact keyword overlap = 0")
    print("Feature representation: Binary word (1-2) + binary character (2-4)")
    print("Model: Logistic Regression")
    print("C: 1.0")
    print("Threshold: 0.50")
    print()
    print(
        f"Accuracy          = {accuracy_score(holdout_df['label'], predictions) * 100:.2f}%"
    )
    print(
        f"Balanced Accuracy = {balanced_accuracy_score(holdout_df['label'], predictions) * 100:.2f}%"
    )
    print(
        f"Precision         = {precision_score(holdout_df['label'], predictions, zero_division=0) * 100:.2f}%"
    )
    print(
        f"Recall            = {recall_score(holdout_df['label'], predictions, zero_division=0) * 100:.2f}%"
    )
    print(
        f"F1-Score          = {f1_score(holdout_df['label'], predictions, zero_division=0) * 100:.2f}%"
    )
    print(
        f"Macro F1          = {f1_score(holdout_df['label'], predictions, average='macro', zero_division=0) * 100:.2f}%"
    )
    print(
        f"Confusion Matrix  = {confusion_matrix(holdout_df['label'], predictions, labels=[0, 1]).tolist()}"
    )
    print()
    print("PASS: valid unseen-keyword evaluation completed.")
    print("Production artifacts were NOT changed.")


if __name__ == "__main__":
    main()
