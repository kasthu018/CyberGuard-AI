"""Regression checks for the source-backed classification pipeline."""

import sys
from pathlib import Path

import joblib


PROJECT_DIR = Path(__file__).resolve().parents[1]
APP_DIR = PROJECT_DIR / "app"
MODEL_FILE = PROJECT_DIR / "models" / "model.pkl"
VECTORIZER_FILE = PROJECT_DIR / "models" / "vectorizer.pkl"

sys.path.insert(0, str(APP_DIR))

from classification_rules import (  # noqa: E402
    DECISION_THRESHOLD,
    classify_probability_and_severity,
    detect_harassment_categories,
    display_categories,
)


def check(actual, expected, description):
    if actual != expected:
        raise AssertionError(
            f"{description}: expected {expected!r}, received {actual!r}"
        )


def matched_categories(message):
    return [
        match["category"]
        for match in detect_harassment_categories(message)
    ]


def test_threshold_and_severity_rules():
    cases = [
        (0.49, ["appearance"], "Non-Cyberbullying", "Non-Cyberbullying"),
        (0.50, ["appearance"], "Cyberbullying", "High"),
        (0.80, ["sexual"], "Cyberbullying", "High"),
        (0.80, ["political"], "Cyberbullying", "Medium"),
        (0.80, ["racial"], "Cyberbullying", "Medium"),
        (0.80, ["intelligence"], "Cyberbullying", "Low"),
        (0.80, ["generic"], "Cyberbullying", "Unmapped Category"),
        (0.80, [], "Cyberbullying", "Unmapped Category"),
        (0.80, ["intelligence", "appearance"], "Cyberbullying", "High"),
    ]
    for probability, categories, classification, severity in cases:
        decision = classify_probability_and_severity(probability, categories)
        check(
            decision["classification"],
            classification,
            f"classification for p={probability}, categories={categories}",
        )
        check(
            decision["severity"],
            severity,
            f"severity for p={probability}, categories={categories}",
        )

    check(DECISION_THRESHOLD, 0.50, "documented decision threshold")


def test_source_lexicon_matching():
    appearance = matched_categories("She looks fat and ugly.")
    if "appearance" not in appearance:
        raise AssertionError("fat/ugly should match the appearance category")

    intelligence = matched_categories("You are dumb and stupid.")
    if "intelligence" not in intelligence:
        raise AssertionError("dumb/stupid should match the intelligence category")

    moron_categories = matched_categories("You are a moron, get lost.")
    if "intelligence" not in moron_categories:
        raise AssertionError("moron should match the Rezvan intelligence category")

    check(
        display_categories(["appearance", "intelligence"]),
        "Appearance, Intelligence",
        "display categories",
    )


def test_trained_model_artifacts():
    model = joblib.load(MODEL_FILE)
    vectorizer = joblib.load(VECTORIZER_FILE)
    class_values = {int(value) for value in model.classes_}
    check(class_values, {0, 1}, "trained Logistic Regression classes")

    examples = [
        "you are a moron get lost",
        "you look beautiful today",
    ]
    transformed = vectorizer.transform(examples)
    probabilities = model.predict_proba(transformed)
    if probabilities.shape != (2, 2):
        raise AssertionError(
            f"unexpected probability array shape: {probabilities.shape}"
        )
    if not ((probabilities >= 0).all() and (probabilities <= 1).all()):
        raise AssertionError("model probabilities must stay between 0 and 1")


def main():
    checks = [
        ("threshold and severity", test_threshold_and_severity_rules),
        ("source lexicon", test_source_lexicon_matching),
        ("trained artifacts", test_trained_model_artifacts),
    ]
    for name, test_function in checks:
        test_function()
        print(f"PASS: {name}")
    print("All source-backed regression checks passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
