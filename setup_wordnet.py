"""Download the official WordNet corpus required for local report lookups."""

try:
    import nltk
except ImportError as error:
    raise SystemExit(
        "NLTK is not installed. Run: pip install -r requirements.txt"
    ) from error


print("Downloading the Princeton WordNet corpus through NLTK...")
if not nltk.download("wordnet"):
    raise SystemExit("WordNet download failed. Check the internet connection.")

from nltk.corpus import wordnet

test_results = wordnet.synsets("angry")
if not test_results:
    raise SystemExit("WordNet installed, but the verification lookup failed.")

print("WordNet setup completed successfully.")
print(f"Verification: angry -> {test_results[0].definition()}")
