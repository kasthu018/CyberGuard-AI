"""Local Princeton WordNet lookup used by the PDF report.

The application does not scrape Oxford, Cambridge, Merriam-Webster, Hatebase,
or Open English WordNet. Runtime fallback meanings come from the WordNet corpus
installed through NLTK.
"""

import re

try:
    from nltk.corpus import wordnet as _wordnet
except ImportError:
    _wordnet = None


PART_OF_SPEECH_NAMES = {
    "n": "noun",
    "v": "verb",
    "a": "adjective",
    "s": "adjective",
    "r": "adverb",
}


def lookup_wordnet(word, pos=None):
    """Return verified WordNet details, optionally constrained by part of speech.

    ``pos`` may be one of: noun/n, verb/v, adjective/a, or adverb/r.
    Existing callers may omit it and retain the original first-synset behaviour.
    """
    if _wordnet is None:
        return None

    normalised_word = str(word).strip().lower()
    if not normalised_word:
        return None

    pos_aliases = {
        "noun": _wordnet.NOUN,
        "n": _wordnet.NOUN,
        "verb": _wordnet.VERB,
        "v": _wordnet.VERB,
        "adjective": _wordnet.ADJ,
        "adj": _wordnet.ADJ,
        "a": _wordnet.ADJ,
        "adverb": _wordnet.ADV,
        "adv": _wordnet.ADV,
        "r": _wordnet.ADV,
    }
    requested_pos = pos_aliases.get(str(pos).lower()) if pos else None

    try:
        synsets = (
            _wordnet.synsets(normalised_word, pos=requested_pos)
            if requested_pos
            else _wordnet.synsets(normalised_word)
        )
    except LookupError:
        return None

    # If a conservative POS hint found nothing, fall back to the original
    # general lookup instead of dropping the word from the report.
    if not synsets and requested_pos:
        try:
            synsets = _wordnet.synsets(normalised_word)
        except LookupError:
            return None

    if not synsets:
        return None

    primary_synset = synsets[0]

    # WordNet occasionally embeds old example/citation fragments in a
    # definition (for example repeated semicolons followed by an author name).
    # Keep the lexical definition while removing those report-unfriendly tails.
    meaning = primary_synset.definition().strip()
    meaning = re.sub(r"\s*;\s*;+(?:\s*;)*\s*(?:-\s*[^;]+)?\s*$", "", meaning).strip()
    meaning = re.sub(r"\s{2,}", " ", meaning)

    synonyms = []
    for synset in synsets[:5]:
        for lemma_name in synset.lemma_names():
            synonym = lemma_name.replace("_", " ")
            if (
                synonym.lower() != normalised_word
                and synonym.lower() not in {item.lower() for item in synonyms}
            ):
                synonyms.append(synonym)
            if len(synonyms) >= 5:
                break
        if len(synonyms) >= 5:
            break

    part_of_speech = PART_OF_SPEECH_NAMES.get(
        primary_synset.pos(),
        "word",
    )
    return {
        "term": normalised_word,
        "meaning": meaning,
        "synonyms": ", ".join(synonyms) if synonyms else "None listed",
        "category": (
            f"General English {part_of_speech} / Context-dependent meaning"
        ),
        "source": "Princeton WordNet via NLTK",
        "synset": primary_synset.name(),
    }


def wordnet_is_available():
    if _wordnet is None:
        return False
    try:
        _wordnet.ensure_loaded()
        return True
    except LookupError:
        return False
