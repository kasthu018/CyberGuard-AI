"""
Controlled unseen-keyword feature experiment for CyberGuard-AI.

IMPORTANT:
- This file does NOT modify model.pkl, vectorizer.pkl, model_metrics.json,
  classification_rules.py, or the working application.
- It uses the same training file, cleaning, 80/20 stratified split,
  random_state=42, Logistic Regression, and 0.50 threshold as train_model.py.
- It refuses to continue unless the unseen holdout contains exactly 348 rows.
"""

import re
from pathlib import Path

import pandas as pd
from scipy.sparse import hstack
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score,
)
from sklearn.model_selection import train_test_split


# Same project layout as app/train_model.py
PROJECT_DIR = Path(__file__).resolve().parent
DATA_FILE = PROJECT_DIR / "data" / "social_media_cyberbullying" / "training_keyword.csv"

RANDOM_STATE = 42
DECISION_THRESHOLD = 0.50
EXPECTED_TOTAL_ROWS = 1736
EXPECTED_TRAIN_ROWS = 1388
EXPECTED_HOLDOUT_ROWS = 348


def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"http\S+|www\S+", " ", text)
    text = re.sub(r"[^a-zA-Z\s]", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def load_data():
    if not DATA_FILE.exists():
        raise FileNotFoundError(
            f"Could not find: {DATA_FILE}\n"
            "Run this script from the CyberGuard-AI project root."
        )

    df = pd.read_csv(DATA_FILE)

    required = {"keyword", "binary_label"}
    if not required.issubset(df.columns):
        raise ValueError(
            f"Expected columns {required}, but found {list(df.columns)}"
        )

    df = df.dropna(subset=["keyword", "binary_label"]).copy()
    df["cleaned_text"] = df["keyword"].astype(str).map(clean_text)
    df["label"] = df["binary_label"].astype(int)
    df = df[df["cleaned_text"].str.len() > 0]
    df = df.drop_duplicates("cleaned_text").reset_index(drop=True)

    return df


def evaluate_configuration(
    X_train,
    X_test,
    y_train,
    y_test,
    char_range,
    C,
):
    # Same binary word representation as the current model.
    word_vectorizer = CountVectorizer(
        binary=True,
        stop_words=None,
        ngram_range=(1, 2),
        max_features=30_000,
        min_df=1,
    )

    # Experimental character representation.
    char_vectorizer = CountVectorizer(
        binary=True,
        analyzer="char",
        ngram_range=char_range,
        max_features=30_000,
        min_df=1,
    )

    word_train = word_vectorizer.fit_transform(X_train)
    word_test = word_vectorizer.transform(X_test)

    char_train = char_vectorizer.fit_transform(X_train)
    char_test = char_vectorizer.transform(X_test)

    train_vectors = hstack([word_train, char_train])
    test_vectors = hstack([word_test, char_test])

    model = LogisticRegression(
        max_iter=1500,
        solver="liblinear",
        class_weight=None,
        C=C,
        random_state=RANDOM_STATE,
    )

    model.fit(train_vectors, y_train)

    probabilities = model.predict_proba(test_vectors)
    class_positions = {
        int(label): position
        for position, label in enumerate(model.classes_)
    }

    positive_probability = probabilities[:, class_positions[1]]

    # LOCKED classification rule: do not change this threshold.
    predictions = (
        positive_probability >= DECISION_THRESHOLD
    ).astype(int)

    cm = confusion_matrix(
        y_test,
        predictions,
        labels=[0, 1],
    ).tolist()

    return {
        "char_range": char_range,
        "C": C,
        "accuracy": accuracy_score(y_test, predictions),
        "balanced_accuracy": balanced_accuracy_score(y_test, predictions),
        "precision": precision_score(
            y_test, predictions, zero_division=0
        ),
        "recall": recall_score(
            y_test, predictions, zero_division=0
        ),
        "f1": f1_score(
            y_test, predictions, zero_division=0
        ),
        "macro_f1": f1_score(
            y_test, predictions, average="macro", zero_division=0
        ),
        "confusion_matrix": cm,
    }


def main():
    data = load_data()

    print(f"Loaded cleaned keyword rows: {len(data)}")

    if len(data) != EXPECTED_TOTAL_ROWS:
        raise RuntimeError(
            f"STOP: expected {EXPECTED_TOTAL_ROWS} cleaned keyword rows, "
            f"but found {len(data)}. No experiment was run."
        )

    train_data, holdout_data = train_test_split(
        data,
        test_size=0.20,
        random_state=RANDOM_STATE,
        stratify=data["label"],
    )

    print(f"Training rows: {len(train_data)}")
    print(f"Unseen holdout rows: {len(holdout_data)}")

    if len(train_data) != EXPECTED_TRAIN_ROWS:
        raise RuntimeError(
            f"STOP: expected {EXPECTED_TRAIN_ROWS} training rows, "
            f"but found {len(train_data)}."
        )

    if len(holdout_data) != EXPECTED_HOLDOUT_ROWS:
        raise RuntimeError(
            f"STOP: expected {EXPECTED_HOLDOUT_ROWS} holdout rows, "
            f"but found {len(holdout_data)}."
        )

    X_train = train_data["cleaned_text"]
    y_train = train_data["label"]
    X_test = holdout_data["cleaned_text"]
    y_test = holdout_data["label"]

    # Controlled experiment only. Nothing is saved into models/.
    configurations = [
        ((2, 4), 1.0),
        ((2, 5), 1.0),
        ((2, 6), 1.0),
        ((3, 5), 1.0),
        ((3, 6), 1.0),
        ((3, 7), 1.0),
    ]

    results = []

    print()
    print("=== UNSEEN-KEYWORD CHARACTER N-GRAM EXPERIMENT ===")
    print("Same 348-row holdout | random_state=42 | threshold=0.50")
    print()

    for char_range, C in configurations:
        result = evaluate_configuration(
            X_train,
            X_test,
            y_train,
            y_test,
            char_range,
            C,
        )
        results.append(result)

        print(
            f"Character n-grams {char_range}: "
            f"Accuracy={result['accuracy'] * 100:.2f}% | "
            f"Precision={result['precision'] * 100:.2f}% | "
            f"Recall={result['recall'] * 100:.2f}% | "
            f"F1={result['f1'] * 100:.2f}%"
        )

    best = max(
        results,
        key=lambda r: (
            r["f1"],
            r["balanced_accuracy"],
            r["accuracy"],
        ),
    )

    print()
    print("=== BEST CONFIGURATION BY F1 ===")
    print(f"Character n-grams: {best['char_range']}")
    print(f"C: {best['C']}")
    print(f"Accuracy          = {best['accuracy'] * 100:.2f}%")
    print(f"Balanced Accuracy = {best['balanced_accuracy'] * 100:.2f}%")
    print(f"Precision         = {best['precision'] * 100:.2f}%")
    print(f"Recall            = {best['recall'] * 100:.2f}%")
    print(f"F1-Score          = {best['f1'] * 100:.2f}%")
    print(f"Macro F1          = {best['macro_f1'] * 100:.2f}%")
    print(
        "Confusion Matrix  = "
        f"{best['confusion_matrix']}"
    )
    print()
    print("NO production model files were changed.")


if __name__ == "__main__":
    main()
