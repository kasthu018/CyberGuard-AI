
import json
import os
import re
import tempfile
from pathlib import Path


APP_DIR = Path(__file__).resolve().parent
PROJECT_DIR = APP_DIR.parent
DATA_DIR = PROJECT_DIR / "data" / "social_media_cyberbullying"
MODELS_DIR = PROJECT_DIR / "models"

MODELS_DIR.mkdir(parents=True, exist_ok=True)

os.environ.setdefault(
    "MPLCONFIGDIR",
    str(Path(tempfile.gettempdir()) / "cyberbullying_matplotlib_cache"),
)


import joblib
import matplotlib
import numpy as np
import pandas as pd
import sklearn

from scipy.sparse import hstack

from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)

from sklearn.model_selection import train_test_split


from combined_vectorizer import BinaryWordCharVectorizer


from classification_rules import (
    CLASSIFICATION_SOURCE,
    DECISION_THRESHOLD,
    LEXICON_SOURCE,
    SEVERITY_SOURCE,
    detect_harassment_categories,
    display_categories,
    severity_from_categories,
)


matplotlib.use("Agg")

import matplotlib.pyplot as plt


# =========================================================
# FILE PATHS
# =========================================================

KEYWORD_TRAIN_FILE = (
    DATA_DIR / "training_keyword.csv"
)

KEYWORD_DATABASE_FILE = (
    DATA_DIR / "model_keyword_database.csv"
)

MODEL_FILE = (
    MODELS_DIR / "model.pkl"
)

VECTORIZER_FILE = (
    MODELS_DIR / "vectorizer.pkl"
)

METRICS_FILE = (
    MODELS_DIR / "model_metrics.json"
)

COMPARISON_FILE = (
    MODELS_DIR / "platform_model_comparison.json"
)

CONFUSION_MATRIX_FILE = (
    MODELS_DIR / "confusion_matrix.png"
)

CLASSIFICATION_REPORT_FILE = (
    MODELS_DIR / "classification_report.png"
)

FEATURE_IMPORTANCE_FILE = (
    MODELS_DIR / "feature_importance.png"
)

RANDOM_STATE = 42


# =========================================================
# TEXT CLEANING
# =========================================================

def clean_text(text):
    """
    Apply the same basic text cleaning used by the application.

    IMPORTANT:
    Training and inference must use the same representation. URLs are removed,
    punctuation/symbols are removed, alphabetic content is retained, and
    whitespace is collapsed.
    """

    text = str(text).lower()

    text = re.sub(
        r"http\S+|www\S+",
        " ",
        text,
    )

    text = re.sub(
        r"[^a-zA-Z\s]",
        " ",
        text,
    )

    text = re.sub(
        r"\s+",
        " ",
        text,
    )

    return text.strip()


# =========================================================
# LOAD TRAINING DATA
# =========================================================

def load_keyword_training_data():

    dataframe = pd.read_csv(
        KEYWORD_TRAIN_FILE
    )

    dataframe = dataframe.dropna(
        subset=[
            "keyword",
            "binary_label",
        ]
    ).copy()

    dataframe["cleaned_text"] = (
        dataframe["keyword"]
        .astype(str)
        .map(clean_text)
    )

    dataframe["label"] = (
        dataframe["binary_label"]
        .astype(int)
    )

    dataframe = dataframe[
        dataframe["cleaned_text"].str.len() > 0
    ]

    dataframe = dataframe.drop_duplicates(
        "cleaned_text"
    ).reset_index(
        drop=True
    )

    return dataframe



# =========================================================
# KEYWORD-ONLY TRAINING WEIGHTING
# =========================================================

KEYWORD_REPEAT_WEIGHT = 2


def build_keyword_only_training_data(training_data):
    """
    Build the deployment training rows using ONLY the research-derived
    keywords and their original binary labels.

    No external tweet, no invented long sentence, and no carrier/template
    vocabulary is added to model training. Each keyword is repeated twice as
    a uniform sample-weight equivalent so that a keyword explicitly present
    in the research dataset keeps a sufficiently strong Logistic Regression
    signal at the unchanged 0.50 decision threshold.

    Repetition is identical for both classes and therefore does not change
    the class ratio or classification rule.
    """

    rows = []

    for _, row in training_data.iterrows():
        keyword = str(row["cleaned_text"]).strip()
        label = int(row["label"])

        if not keyword:
            continue

        for repeat_index in range(KEYWORD_REPEAT_WEIGHT):
            rows.append(
                {
                    "cleaned_text": keyword,
                    "label": label,
                    "source_type": "research_keyword",
                    "repeat_index": repeat_index + 1,
                }
            )

    return pd.DataFrame(rows)


def combine_original_and_augmented_training_data(training_data):
    """Backward-compatible wrapper used by the rest of this script."""
    return build_keyword_only_training_data(training_data)


# =========================================================
# BUILD MODEL
# =========================================================

def build_model(training_data):
    """
    Build the deployment model using ONLY research-derived keywords.

    Feature representation:
      1. Binary word unigrams/bigrams (presence/absence)
      2. Binary character n-grams (2-4)

    Character n-grams are used to improve robustness to previously unseen
    keyword forms while preserving the existing Logistic Regression model,
    C=1.0, and the fixed 0.50 decision threshold.
    """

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

    word_vectors = word_vectorizer.fit_transform(
        training_data["cleaned_text"]
    )

    char_vectors = char_vectorizer.fit_transform(
        training_data["cleaned_text"]
    )

    training_vectors = hstack(
        [word_vectors, char_vectors],
        format="csr",
    )

    model = LogisticRegression(
        max_iter=1500,
        solver="liblinear",
        class_weight=None,
        C=1.0,
        random_state=RANDOM_STATE,
    )

    model.fit(
        training_vectors,
        training_data["label"],
    )

    combined_vectorizer = BinaryWordCharVectorizer(
        word_vectorizer,
        char_vectorizer,
    )

    return combined_vectorizer, model


# =========================================================
# POSITIVE CLASS PROBABILITY
# =========================================================

def positive_probabilities(
    vectorizer,
    model,
    texts,
):

    probabilities = model.predict_proba(
        vectorizer.transform(texts)
    )

    class_positions = {
        int(class_label): position
        for position, class_label
        in enumerate(model.classes_)
    }

    if 1 not in class_positions:
        raise ValueError(
            "The trained model does not contain positive class 1."
        )

    return probabilities[
        :,
        class_positions[1],
    ]


# =========================================================
# MODEL EVALUATION
# =========================================================

def evaluate(
    vectorizer,
    model,
    test_data,
):

    probabilities = positive_probabilities(
        vectorizer,
        model,
        test_data["cleaned_text"],
    )

    # Article-based classification rule:
    #
    # Probability >= 0.50
    #       -> Cyberbullying
    #
    # Probability < 0.50
    #       -> Non-Cyberbullying

    predictions = (
        probabilities >= DECISION_THRESHOLD
    ).astype(int)

    actual = test_data[
        "label"
    ].to_numpy()

    precision, recall, f1_score, _ = (
        precision_recall_fscore_support(
            actual,
            predictions,
            average="binary",
            zero_division=0,
        )
    )

    macro_f1 = (
        precision_recall_fscore_support(
            actual,
            predictions,
            average="macro",
            zero_division=0,
        )[2]
    )

    return {
        "accuracy": float(
            accuracy_score(
                actual,
                predictions,
            )
        ),

        "balanced_accuracy": float(
            balanced_accuracy_score(
                actual,
                predictions,
            )
        ),

        "precision": float(
            precision
        ),

        "recall": float(
            recall
        ),

        "f1_score": float(
            f1_score
        ),

        "macro_f1_score": float(
            macro_f1
        ),

        "confusion_matrix": confusion_matrix(
            actual,
            predictions,
            labels=[
                0,
                1,
            ],
        ).tolist(),

        "predictions": predictions,
    }


# =========================================================
# SENTENCE-CARRIER CONSISTENCY EVALUATION
# =========================================================

def build_sentence_consistency_data(training_data):
    """
    Embed every research-derived training keyword inside several unseen
    carrier sentences.

    This is a robustness/consistency check for the lecturer-required use case:
    a model trained on keywords is later asked to classify longer messages.

    IMPORTANT:
    - The expected label is inherited from the original keyword row.
    - This is NOT an independent real-world generalisation benchmark because
      the keyword itself was seen during deployment training.
    - The test measures whether surrounding sentence words dilute or reverse
      the learned keyword signal at the fixed 0.50 decision threshold.
    """

    templates = (
        "you said {keyword} in your message today",
        "someone wrote {keyword} in this social media comment",
        "the message posted online included {keyword} in the text",
    )

    rows = []

    for _, row in training_data.iterrows():
        keyword = str(row["cleaned_text"]).strip()
        label = int(row["label"])

        if not keyword:
            continue

        for template_id, template in enumerate(templates, start=1):
            sentence = clean_text(
                template.format(keyword=keyword)
            )

            rows.append(
                {
                    "cleaned_text": sentence,
                    "label": label,
                    "source_keyword": keyword,
                    "template_id": template_id,
                }
            )

    return pd.DataFrame(rows)


# =========================================================
# FEATURE IMPORTANCE
# =========================================================

def ranked_unigram_features(
    vectorizer,
    model,
    class_name,
    limit=15,
):
    """
    Return the strongest single-word Logistic Regression features from the
    word component of the combined word + character representation.
    """

    word_vectorizer = getattr(
        vectorizer,
        "word_vectorizer",
        vectorizer,
    )

    features = word_vectorizer.get_feature_names_out()
    coefficients = model.coef_[0][:len(features)]

    unigram_positions = []

    for position, feature in enumerate(features):
        word_feature = str(feature)

        if (
            " " not in word_feature
            and word_feature.isalpha()
            and len(word_feature) >= 3
        ):
            unigram_positions.append(position)

    ranked = sorted(
        unigram_positions,
        key=lambda position: coefficients[position],
        reverse=(class_name == "Cyberbullying"),
    )[:limit]

    return [
        (
            str(features[position]),
            float(coefficients[position]),
        )
        for position in ranked
    ]


# =========================================================
# SAVE KEYWORD DATABASE
# =========================================================

def save_model_keyword_database(
    vectorizer,
    model,
):

    """
    Create the model keyword table from
    Logistic Regression coefficients.
    """

    rows = []

    for classification in (
        "Cyberbullying",
        "Non-Cyberbullying",
    ):

        ranked_keywords = (
            ranked_unigram_features(
                vectorizer,
                model,
                classification,
                limit=15,
            )
        )

        for rank, (
            keyword,
            coefficient,
        ) in enumerate(
            ranked_keywords,
            start=1,
        ):

            matches = (
                detect_harassment_categories(
                    keyword
                )
            )

            categories = []
            sources = []

            for match in matches:

                if (
                    match["category"]
                    not in categories
                ):
                    categories.append(
                        match["category"]
                    )

                if (
                    match["source"]
                    not in sources
                ):
                    sources.append(
                        match["source"]
                    )

            severity = (
                severity_from_categories(
                    categories
                )
                if classification
                == "Cyberbullying"
                else
                "Non-Cyberbullying"
            )

            rows.append(
                {
                    "rank_within_class":
                        rank,

                    "keyword":
                        keyword,

                    "classification":
                        classification,

                    "lr_coefficient":
                        round(
                            coefficient,
                            8,
                        ),

                    "source_category":
                        display_categories(
                            categories
                        ),

                    "severity":
                        severity,

                    "category_source":
                        (
                            "; ".join(
                                sources
                            )
                            if sources
                            else
                            "None"
                        ),
                }
            )

    pd.DataFrame(
        rows
    ).to_csv(
        KEYWORD_DATABASE_FILE,
        index=False,
    )


# =========================================================
# SAVE EVALUATION VISUALS
# =========================================================

def save_evaluation_visuals(
    vectorizer,
    model,
    evaluation_data,
    result,
):

    actual = (
        evaluation_data[
            "label"
        ].to_numpy()
    )

    predictions = result[
        "predictions"
    ]

    # -----------------------------------------------------
    # Confusion Matrix
    # -----------------------------------------------------

    matrix = np.array(
        result[
            "confusion_matrix"
        ]
    )

    figure, axis = plt.subplots(
        figsize=(6, 4)
    )

    image = axis.imshow(
        matrix
    )

    for row in range(2):

        for column in range(2):

            axis.text(
                column,
                row,
                str(
                    matrix[
                        row,
                        column
                    ]
                ),
                ha="center",
                va="center",
            )

    axis.set_xticks(
        [0, 1],
        [
            "N-CB",
            "CB",
        ],
    )

    axis.set_yticks(
        [0, 1],
        [
            "N-CB",
            "CB",
        ],
    )

    axis.set_xlabel(
        "Predicted"
    )

    axis.set_ylabel(
        "Actual"
    )

    axis.set_title(
        "Confusion Matrix - Keyword-in-Sentence Consistency Test"
    )

    figure.colorbar(
        image,
        ax=axis,
    )

    figure.tight_layout()

    figure.savefig(
        CONFUSION_MATRIX_FILE,
        dpi=300,
        bbox_inches="tight",
    )

    plt.close(
        figure
    )

    # -----------------------------------------------------
    # Classification Report
    # -----------------------------------------------------

    report_text = classification_report(
        actual,
        predictions,
        target_names=[
            "Non-Cyberbullying",
            "Cyberbullying",
        ],
        digits=4,
        zero_division=0,
    )

    figure, axis = plt.subplots(
        figsize=(8, 4.5)
    )

    axis.text(
        0.02,
        0.88,
        report_text,
        fontsize=10,
        fontfamily="monospace",
        va="top",
    )

    axis.axis(
        "off"
    )

    axis.set_title(
        "Classification Report - Keyword-in-Sentence Consistency Test"
    )

    figure.tight_layout()

    figure.savefig(
        CLASSIFICATION_REPORT_FILE,
        dpi=300,
        bbox_inches="tight",
    )

    plt.close(
        figure
    )

    # -----------------------------------------------------
    # Feature Importance
    # -----------------------------------------------------

    positive_features = (
        ranked_unigram_features(
            vectorizer,
            model,
            "Cyberbullying",
            limit=15,
        )
    )

    keywords = [
        keyword
        for keyword, _
        in reversed(
            positive_features
        )
    ]

    coefficients = [
        coefficient
        for _, coefficient
        in reversed(
            positive_features
        )
    ]

    figure, axis = plt.subplots(
        figsize=(7, 5.2)
    )

    axis.barh(
        keywords,
        coefficients,
    )

    axis.set_xlabel(
        "Logistic Regression Coefficient"
    )

    axis.set_title(
        "Top 15 Single-Word Cyberbullying Features"
    )

    figure.tight_layout()

    figure.savefig(
        FEATURE_IMPORTANCE_FILE,
        dpi=300,
        bbox_inches="tight",
    )

    plt.close(
        figure
    )


# =========================================================
# MAIN TRAINING PROCESS
# =========================================================

def main():

    # -----------------------------------------------------
    # Load cleaned keyword dataset
    # -----------------------------------------------------

    all_training_data = load_keyword_training_data()

    # -----------------------------------------------------
    # Diagnostic 80/20 keyword holdout
    # -----------------------------------------------------
    #
    # This remains as a diagnostic for completely unseen isolated keywords.
    # It is intentionally NOT used as the primary deployment sentence metric,
    # because a word-only binary feature model cannot represent a held-out keyword that
    # never appeared in the fitted vocabulary.

    benchmark_train, benchmark_holdout = train_test_split(
        all_training_data,
        test_size=0.20,
        random_state=RANDOM_STATE,
        stratify=all_training_data["label"],
    )

    benchmark_overlap = set(
        benchmark_train["cleaned_text"]
    ).intersection(
        set(benchmark_holdout["cleaned_text"])
    )

    if benchmark_overlap:
        raise ValueError(
            "Benchmark training/holdout keyword overlap detected: "
            f"{len(benchmark_overlap)}"
        )

    benchmark_training_data = build_keyword_only_training_data(
        benchmark_train
    )

    benchmark_vectorizer, benchmark_model = build_model(
        benchmark_training_data
    )

    benchmark_result = evaluate(
        benchmark_vectorizer,
        benchmark_model,
        benchmark_holdout,
    )

    # -----------------------------------------------------
    # Train final deployment model on ALL research keywords ONLY
    # -----------------------------------------------------

    deployment_training_data = build_keyword_only_training_data(
        all_training_data
    )

    deployment_vectorizer, deployment_model = build_model(
        deployment_training_data
    )

    # -----------------------------------------------------
    # Lecturer-aligned keyword-in-sentence consistency test
    # -----------------------------------------------------

    sentence_consistency_data = build_sentence_consistency_data(
        all_training_data
    )

    sentence_consistency_result = evaluate(
        deployment_vectorizer,
        deployment_model,
        sentence_consistency_data,
    )

    # Save the main evaluation visuals from the sentence consistency test.
    # The 80/20 keyword holdout remains recorded separately in JSON metrics.
    save_evaluation_visuals(
        deployment_vectorizer,
        deployment_model,
        sentence_consistency_data,
        sentence_consistency_result,
    )

    # -----------------------------------------------------
    # Save deployment model
    # -----------------------------------------------------

    joblib.dump(
        deployment_model,
        MODEL_FILE,
    )

    joblib.dump(
        deployment_vectorizer,
        VECTORIZER_FILE,
    )

    # -----------------------------------------------------
    # Save exact training lookup
    # -----------------------------------------------------

    TRAINING_LOOKUP_FILE = (
        MODELS_DIR
        / "training_lookup.pkl"
    )

    training_lookup = dict(
        zip(
            all_training_data["cleaned_text"],
            all_training_data["label"],
        )
    )

    joblib.dump(
        training_lookup,
        TRAINING_LOOKUP_FILE,
    )

    # -----------------------------------------------------
    # Save keyword database
    # -----------------------------------------------------

    save_model_keyword_database(
        deployment_vectorizer,
        deployment_model,
    )

    # -----------------------------------------------------
    # Dataset statistics
    # -----------------------------------------------------

    binary_counts = {
        "Non-Cyberbullying": int(
            (all_training_data["label"] == 0).sum()
        ),
        "Cyberbullying": int(
            (all_training_data["label"] == 1).sum()
        ),
    }

    # -----------------------------------------------------
    # Model metrics
    # -----------------------------------------------------

    metrics = {
        "model": "Logistic Regression",

        "vectorizer": (
            "Binary word unigrams/bigrams + binary character n-grams (2-4); "
            "presence/absence; up to 30,000 features per component"
        ),

        "feature_representation": (
            "Binary word unigrams/bigrams + binary character n-grams (2-4)"
        ),

        "dataset": (
            "Research-derived keyword dataset (strict keyword-only training)"
        ),

        "dataset_source": (
            "Combined research/source keyword datasets. The deployment model is trained "
            "only on the labelled keyword strings; no external Twitter evaluation "
            "sentence and no synthetic carrier sentence is used for training."
        ),

        "raw_rows": int(len(all_training_data)),
        "research_keyword_rows": int(len(all_training_data)),
        "keyword_repeat_weight": KEYWORD_REPEAT_WEIGHT,
        "keyword_weighting_rows": int(
            len(deployment_training_data) - len(all_training_data)
        ),
        "deployment_training_rows": int(
            len(deployment_training_data)
        ),

        "binary_label_counts_after_cleaning": binary_counts,

        "label_mapping": {
            "0": "Non-Cyberbullying",
            "1": "Cyberbullying",
        },

        "training_strategy": (
            "Strict keyword-only training. Each research-derived keyword keeps "
            "its original binary label and is repeated uniformly twice as a "
            "sample-weight equivalent. No long evaluation sentence or synthetic "
            "carrier sentence is used for model fitting."
        ),

        "class_weight": "None (natural research-dataset class distribution)",

        # -------------------------------------------------
        # PRIMARY: keyword-in-sentence consistency metrics
        # -------------------------------------------------

        "evaluation_method": (
            "Keyword-in-sentence consistency test. The final deployment "
            "model is trained only on all research-derived keyword strings. "
            "Evaluation then embeds each known keyword in "
            "three DIFFERENT carrier templates and applies the unchanged 0.50 "
            "probability threshold."
        ),

        "evaluation_caution": (
            "This is a consistency/robustness test for the lecturer-required "
            "keyword-to-sentence workflow, not an independent real-world "
            "generalisation benchmark, because the embedded keyword itself "
            "was present during deployment training."
        ),

        "sentence_consistency_rows": int(
            len(sentence_consistency_data)
        ),

        "sentence_consistency_accuracy": round(
            sentence_consistency_result["accuracy"], 4
        ),
        "sentence_consistency_balanced_accuracy": round(
            sentence_consistency_result["balanced_accuracy"], 4
        ),
        "sentence_consistency_precision": round(
            sentence_consistency_result["precision"], 4
        ),
        "sentence_consistency_recall": round(
            sentence_consistency_result["recall"], 4
        ),
        "sentence_consistency_f1_score": round(
            sentence_consistency_result["f1_score"], 4
        ),
        "sentence_consistency_macro_f1_score": round(
            sentence_consistency_result["macro_f1_score"], 4
        ),
        "sentence_consistency_confusion_matrix": (
            sentence_consistency_result["confusion_matrix"]
        ),

        # -------------------------------------------------
        # SECONDARY DIAGNOSTIC: unseen isolated keywords
        # -------------------------------------------------

        "keyword_holdout_diagnostic_method": (
            "Stratified 80/20 holdout of isolated keywords. The benchmark "
            "model is fitted ONLY on the 1,388 training keywords and evaluated "
            "on the 348 completely held-out keywords; no exact keyword overlap "
            "is permitted. This diagnostic tests unseen-keyword generalisation "
            "and is retained separately from the known-keyword sentence "
            "consistency test."
        ),
        "keyword_holdout_training_rows": int(len(benchmark_train)),
        "keyword_holdout_rows": int(len(benchmark_holdout)),
        "keyword_holdout_accuracy": round(
            benchmark_result["accuracy"], 4
        ),
        "keyword_holdout_balanced_accuracy": round(
            benchmark_result["balanced_accuracy"], 4
        ),
        "keyword_holdout_precision": round(
            benchmark_result["precision"], 4
        ),
        "keyword_holdout_recall": round(
            benchmark_result["recall"], 4
        ),
        "keyword_holdout_f1_score": round(
            benchmark_result["f1_score"], 4
        ),
        "keyword_holdout_macro_f1_score": round(
            benchmark_result["macro_f1_score"], 4
        ),
        "keyword_holdout_confusion_matrix": (
            benchmark_result["confusion_matrix"]
        ),

        "decision_threshold": DECISION_THRESHOLD,

        "classification_rule": (
            "Probability >= 0.50 is Cyberbullying; "
            "probability < 0.50 is Non-Cyberbullying."
        ),

        "classification_rule_source": CLASSIFICATION_SOURCE,

        "severity_rule": {
            "High": "Sexual or appearance-related Cyberbullying",
            "Medium": "Political or racial Cyberbullying",
            "Low": "Intelligence-related Cyberbullying",
            "Non-Cyberbullying": "Probability below 0.50",
            "Unmapped Category": (
                "Probability at least 0.50 but no source category match"
            ),
        },

        "severity_rule_source": SEVERITY_SOURCE,
        "category_lexicon_source": LEXICON_SOURCE,

        "keyword_database": str(
            KEYWORD_DATABASE_FILE.relative_to(PROJECT_DIR)
        ),

        "random_state": RANDOM_STATE,
        "scikit_learn_version": sklearn.__version__,

        "limitation": (
            "The source labels remain keyword-level research evidence. "
            "The source labels remain lexical keyword evidence rather than genuine "
            "conversational ground truth. The model does "
            "not by itself establish repetition, intent, power imbalance, or "
            "actual harm. Context-dependent uses, quotations, identity terms, "
            "and mixed messages can still be misclassified."
        ),
    }

    # -----------------------------------------------------
    # Save metrics
    # -----------------------------------------------------

    with METRICS_FILE.open(
        "w",
        encoding="utf-8",
    ) as metrics_file:
        json.dump(
            metrics,
            metrics_file,
            indent=4,
        )

    # -----------------------------------------------------
    # Save comparison information
    # -----------------------------------------------------

    comparison = {
        "Keyword-in-Sentence Consistency Test": {
            "training_rows": int(len(deployment_training_data)),
            "test_rows": int(len(sentence_consistency_data)),
            "metrics": {
                key: value
                for key, value in sentence_consistency_result.items()
                if key != "predictions"
            },
            "caution": (
                "Known-keyword consistency test; not an independent "
                "real-world generalisation benchmark."
            ),
        },
        "Unseen Keyword Holdout Diagnostic": {
            "training_rows": int(len(benchmark_training_data)),
            "source_keyword_training_rows": int(len(benchmark_train)),
            "holdout_rows": int(len(benchmark_holdout)),
            "metrics": {
                key: value
                for key, value in benchmark_result.items()
                if key != "predictions"
            },
        },
    }

    with COMPARISON_FILE.open(
        "w",
        encoding="utf-8",
    ) as comparison_file:
        json.dump(
            comparison,
            comparison_file,
            indent=4,
        )

    # -----------------------------------------------------
    # Print final results
    # -----------------------------------------------------

    print(
        json.dumps(
            metrics,
            indent=2,
        )
    )

    print(
        f"Saved keyword database: "
        f"{KEYWORD_DATABASE_FILE}"
    )


# =========================================================
# RUN
# =========================================================

if __name__ == "__main__":
    main()