"""
Combined binary word + character n-gram transformer for CyberGuard-AI.

The wrapper intentionally exposes a scikit-learn-style transform() method so
the existing application prediction pipeline can continue calling:
    fitted_vectorizer.transform([text])

It does not change the Logistic Regression threshold or classification rules.
"""

from scipy.sparse import hstack


class BinaryWordCharVectorizer:
    def __init__(
        self,
        word_vectorizer,
        char_vectorizer,
    ):
        self.word_vectorizer = word_vectorizer
        self.char_vectorizer = char_vectorizer

    def transform(self, texts):
        word_vectors = self.word_vectorizer.transform(texts)
        char_vectors = self.char_vectorizer.transform(texts)
        return hstack(
            [word_vectors, char_vectors],
            format="csr",
        )

    def get_feature_names_out(self):
        word_features = list(
            self.word_vectorizer.get_feature_names_out()
        )
        char_features = list(
            self.char_vectorizer.get_feature_names_out()
        )
        return word_features + char_features
