

import csv
import re
from functools import lru_cache
from pathlib import Path


# =========================================================
# PATHS
# =========================================================

APP_DIR = Path(__file__).resolve().parent
PROJECT_DIR = APP_DIR.parent

DEFAULT_LEXICON_FILE = (
    PROJECT_DIR
    / "data"
    / "social_media_cyberbullying"
    / "harassment_lexicon_rezvan.csv"
)

TRAINING_KEYWORD_FILE = (
    PROJECT_DIR
    / "data"
    / "social_media_cyberbullying"
    / "training_keyword.csv"
)


# =========================================================
# SOURCES
# =========================================================

DECISION_THRESHOLD = 0.50

CLASSIFICATION_SOURCE = (
    "Ho et al. (2020), Detecting Cyberbullying "
    "'Hotspots' on Twitter"
)

SEVERITY_SOURCE = (
    "Talpur and O'Sullivan (2020), "
    "Cyberbullying Severity Detection"
)

LEXICON_SOURCE = (
    "Rezvan et al. (2018), A Quality Type-aware "
    "Annotated Corpus and Lexicon for "
    "Harassment Research"
)

TRAINING_DATASET_SOURCE = (
    "Cleaned research-derived keyword dataset"
)

PROFANITY_SOURCE = (
    "Wan Ali et al. (2021), Identification of "
    "Profane Words in Cyberbullying Incidents "
    "within Social Networks"
)


# =========================================================
# CATEGORY -> SEVERITY
# =========================================================

CATEGORY_TO_SEVERITY = {
    "sexual": "High",
    "appearance": "High",
    "political": "Medium",
    "racial": "Medium",
    "intelligence": "Low",
}


SEVERITY_PRIORITY = {
    "Low": 1,
    "Medium": 2,
    "High": 3,
}


# =========================================================
# CATEGORY ALIASES
# =========================================================

CATEGORY_ALIASES = {
    "sexual": "sexual",

    "racial": "racial",

    "appearance": "appearance",

    "appearance-related": "appearance",

    "intelligence": "intelligence",

    "intellectual": "intelligence",

    "intelligent": "intelligence",

    "politics": "political",

    "politic": "political",

    "political": "political",

    "generic": "generic",

    "positive": "positive",
}


CATEGORY_DISPLAY = {
    "sexual": "Sexual",
    "appearance": "Appearance",
    "political": "Political",
    "racial": "Racial",
    "intelligence": "Intelligence",
    "generic": "Generic",
    "positive": "Positive",
}


# =========================================================
# SUPPLEMENTAL SOURCE-BACKED TERMS
# =========================================================

SOURCE_BACKED_SUPPLEMENTAL_TERMS = {

    "fat": (
        "appearance",
        f"{LEXICON_SOURCE}; {PROFANITY_SOURCE}",
    ),

    "ugly": (
        "appearance",
        f"{LEXICON_SOURCE}; {PROFANITY_SOURCE}",
    ),

    "dumb": (
        "intelligence",
        f"{LEXICON_SOURCE}; {PROFANITY_SOURCE}",
    ),

    "stupid": (
        "intelligence",
        f"{LEXICON_SOURCE}; {PROFANITY_SOURCE}",
    ),
}


# =========================================================
# TEXT NORMALISATION
# =========================================================

def normalise_lexicon_text(value):
    """Return lowercase, space-normalised text."""

    return " ".join(
        re.findall(
            r"[a-z0-9']+",
            str(value).lower(),
        )
    )


# =========================================================
# CATEGORY NORMALISATION
# =========================================================

def canonical_category(value):
    """Convert source labels to the standard categories."""

    normalised = (
        normalise_lexicon_text(value)
        .replace(" ", "-")
    )

    return CATEGORY_ALIASES.get(
        normalised,
        normalised,
    )


def expand_canonical_categories(value):
    """Return one or more existing canonical research categories.

    This does not create any new severity rule. A combined source label such
    as "Sexual | Appearance" is normalised to "sexual-appearance" and then
    expanded into the already-defined categories "sexual" and "appearance".
    Their existing severities are applied normally.
    """

    category = canonical_category(value)

    if not category:
        return []

    if category in CATEGORY_TO_SEVERITY or category in {"generic", "positive"}:
        return [category]

    parts = [
        part.strip()
        for part in category.split("-")
        if part.strip()
    ]

    if (
        len(parts) > 1
        and all(part in CATEGORY_TO_SEVERITY for part in parts)
    ):
        return parts

    return [category]


# =========================================================
# LOAD REZVAN LEXICON
# =========================================================

@lru_cache(maxsize=8)
def load_harassment_lexicon(
    lexicon_path=None
):
    """
    Load the category-labelled Rezvan harassment
    lexicon.
    """

    path = (
        Path(lexicon_path)
        if lexicon_path
        else DEFAULT_LEXICON_FILE
    )

    entries = []

    if path.exists():

        with path.open(
            "r",
            encoding="utf-8-sig",
            newline="",
        ) as csv_file:

            reader = csv.DictReader(
                csv_file
            )

            for row in reader:

                for source_category, raw_term in row.items():

                    term = normalise_lexicon_text(
                        raw_term
                    )

                    if not term:
                        continue

                    category = canonical_category(
                        source_category
                    )

                    entries.append(
                        {
                            "term": term,
                            "category": category,
                            "source": LEXICON_SOURCE,
                        }
                    )

    # Add narrow source-backed supplemental terms
    for (
        term,
        (
            category,
            source,
        ),
    ) in SOURCE_BACKED_SUPPLEMENTAL_TERMS.items():

        entries.append(
            {
                "term": term,
                "category": category,
                "source": source,
            }
        )

    unique_entries = {
        (
            entry["term"],
            entry["category"],
        ): entry
        for entry in entries
    }

    return tuple(
        sorted(
            unique_entries.values(),
            key=lambda entry: (
                -len(
                    entry["term"].split()
                ),
                -len(
                    entry["term"]
                ),
                entry["term"],
                entry["category"],
            ),
        )
    )


# =========================================================
# LOAD CLEANED TRAINING KEYWORD DATASET
# =========================================================

@lru_cache(maxsize=8)
def load_training_keyword_categories(
    dataset_path=None
):
    """
    Load category-labelled keywords from the cleaned
    research-derived training dataset.

    The dataset contains:
        keyword
        binary_label
        risk_level
        category
    """

    path = (
        Path(dataset_path)
        if dataset_path
        else TRAINING_KEYWORD_FILE
    )

    entries = []

    if not path.exists():
        return tuple()

    with path.open(
        "r",
        encoding="utf-8-sig",
        newline="",
    ) as csv_file:

        reader = csv.DictReader(
            csv_file
        )

        for row in reader:

            keyword = normalise_lexicon_text(
                row.get(
                    "keyword",
                    "",
                )
            )

            category = canonical_category(
                row.get(
                    "category",
                    "",
                )
            )

            binary_label = str(
                row.get(
                    "binary_label",
                    "",
                )
            ).strip()

            risk_level = str(
                row.get(
                    "risk_level",
                    "",
                )
            ).strip()

            if not keyword:
                continue

            if not category:
                continue

            entries.append(
                {
                    "term": keyword,
                    "category": category,
                    "source": TRAINING_DATASET_SOURCE,
                    "binary_label": binary_label,
                    "risk_level": risk_level,
                }
            )

    unique_entries = {}

    for entry in entries:

        key = (
            entry["term"],
            entry["category"],
        )

        unique_entries[key] = entry

    return tuple(
        sorted(
            unique_entries.values(),
            key=lambda entry: (
                -len(
                    entry["term"].split()
                ),
                -len(
                    entry["term"]
                ),
                entry["term"],
                entry["category"],
            ),
        )
    )


# =========================================================
# CATEGORY DETECTION
# =========================================================

def detect_harassment_categories(
    message,
    lexicon_path=None,
):
    """
    Detect source-labelled category terms in a message.

    The function checks both:
        1. Rezvan harassment lexicon
        2. Cleaned training keyword dataset

    It does NOT decide whether a message is
    cyberbullying. The Logistic Regression
    probability makes that decision.
    """

    normalised_message = (
        normalise_lexicon_text(
            message
        )
    )

    padded_message = (
        f" {normalised_message} "
    )

    matches = []

    # -----------------------------------------------------
    # 1. Rezvan harassment lexicon
    # -----------------------------------------------------

    for entry in load_harassment_lexicon(
        str(lexicon_path)
        if lexicon_path
        else None
    ):

        term = entry["term"]

        if (
            f" {term} "
            not in padded_message
        ):
            continue

        matches.append(
            {
                "term": term,
                "category": entry["category"],
                "source": entry["source"],
            }
        )

    # -----------------------------------------------------
    # 2. Cleaned training keyword dataset
    # -----------------------------------------------------

    for entry in load_training_keyword_categories():

        term = entry["term"]

        if (
            f" {term} "
            not in padded_message
        ):
            continue

        matches.append(
            {
                "term": term,
                "category": entry["category"],
                "source": entry["source"],
            }
        )

    # -----------------------------------------------------
    # Remove duplicate term/category matches
    # -----------------------------------------------------

    unique_matches = {}

    for match in matches:

        key = (
            match["term"],
            match["category"],
        )

        unique_matches[key] = match

    return list(
        sorted(
            unique_matches.values(),
            key=lambda match: (
                -len(
                    match["term"].split()
                ),
                -len(
                    match["term"]
                ),
                match["term"],
                match["category"],
            ),
        )
    )


# =========================================================
# SEVERITY
# =========================================================

def severity_from_categories(
    categories
):
    """
    Apply Talpur and O'Sullivan's
    category-to-severity mapping.
    """

    mapped = []

    for value in categories:

        for category in expand_canonical_categories(
            value
        ):

            severity = CATEGORY_TO_SEVERITY.get(
                category
            )

            if severity:
                mapped.append(
                    severity
                )

    if not mapped:
        return "Unmapped Category"

    return max(
        mapped,
        key=lambda value:
            SEVERITY_PRIORITY[value],
    )


# =========================================================
# FINAL CLASSIFICATION
# =========================================================

def classify_probability_and_severity(
    probability,
    categories,
    semantic_match=False,
):
    """
    Apply the research-based classification and severity rules.

    Ho et al. (2020):
        Probability >= 0.50 -> Cyberbullying
        Probability < 0.50  -> Non-Cyberbullying

    Talpur and O'Sullivan (2020):
        Sexual / Appearance -> High
        Political / Racial  -> Medium
        Intelligence        -> Low

    The ML probability is the only factor used to determine
    Cyberbullying vs Non-Cyberbullying.
    """

    probability = min(
        max(
            float(probability),
            0.0,
        ),
        1.0,
    )

    # -----------------------------------------------------
    # Ho et al. (2020) classification rule
    # -----------------------------------------------------

    if probability < DECISION_THRESHOLD:
        return {
            "classification": "Non-Cyberbullying",
            "severity": "Non-Cyberbullying",
            "categories": [],
            "probability": probability,
            "threshold": DECISION_THRESHOLD,
            "classification_source": CLASSIFICATION_SOURCE,
            "severity_source": SEVERITY_SOURCE,
        }

    # -----------------------------------------------------
    # Cyberbullying
    # -----------------------------------------------------

    canonical_categories = []

    for value in categories:
        for category in expand_canonical_categories(value):

            if (
                category
                and category not in canonical_categories
            ):
                canonical_categories.append(category)

    # -----------------------------------------------------
    # Talpur and O'Sullivan (2020) severity rule
    # -----------------------------------------------------

    severity = severity_from_categories(
        canonical_categories
    )

    return {
        "classification": "Cyberbullying",
        "severity": severity,
        "categories": canonical_categories,
        "probability": probability,
        "threshold": DECISION_THRESHOLD,
        "classification_source": CLASSIFICATION_SOURCE,
        "severity_source": SEVERITY_SOURCE,
    }

    # -----------------------------------------------------
    # =========================================================
# DISPLAY CATEGORIES
# =========================================================

def display_categories(
    categories
):
    """Create a stable user-facing category label."""

    displayed = []

    for value in categories:

        category = canonical_category(
            value
        )

        label = CATEGORY_DISPLAY.get(
            category,
            category.title(),
        )

        if label not in displayed:
            displayed.append(
                label
            )

    return (
        ", ".join(displayed)
        if displayed
        else "None"
    )