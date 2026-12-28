"""Candidate models. Each one takes raw sentences, so nothing is fitted outside a fold."""

from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline, make_pipeline, make_union

# Keeps $TICKER and % as tokens, because both carry meaning in this domain.
TOKEN = r"(?u)\$?\b\w+\b|%"


def _logistic(alpha: float) -> LogisticRegression:
    return LogisticRegression(alpha=alpha, class_weight="balanced", max_iter=1000)


def _words(ngrams: tuple[int, int]) -> TfidfVectorizer:
    return TfidfVectorizer(ngram_range=ngrams, sublinear_tf=True, token_pattern=TOKEN)


def majority() -> DummyClassifier:
    return DummyClassifier(strategy="most_frequent")


def bigrams_only() -> Pipeline:
    """Two-word phrases without single words, as a simple reference point."""
    return make_pipeline(
        TfidfVectorizer(ngram_range=(2, 2), max_features=5000), _logistic(alpha=0.2)
    )


def naive_bayes() -> Pipeline:
    return make_pipeline(_words((1, 2)), MultinomialNB(alpha=0.1))


def words() -> Pipeline:
    return make_pipeline(_words((1, 2)), _logistic(alpha=0.1))


def words_and_characters() -> Pipeline:
    characters = TfidfVectorizer(
        analyzer="char_wb", ngram_range=(2, 5), sublinear_tf=True, min_df=2
    )
    return make_pipeline(make_union(_words((1, 3)), characters), _logistic(alpha=0.2))


def embedding_head() -> LogisticRegression:
    """Classifier that sits on top of precomputed sentence embeddings."""
    return _logistic(alpha=0.3)


TEXT_MODELS = {
    "Majority class": majority,
    "Two-word phrases only": bigrams_only,
    "Naive Bayes": naive_bayes,
    "Words": words,
    "Words + characters": words_and_characters,
}
FINAL_MODEL = "Words + characters"
