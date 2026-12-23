"""Rebuild the 2022 result, then remove its problems one at a time.

The 2022 notebook fitted TF-IDF and SMOTE on all rows before splitting, so the test set
was class-balanced and contained synthetic sentences.
"""

import warnings

import numpy as np
from imblearn.over_sampling import SMOTE
from joblib import Parallel, delayed
from sklearn.exceptions import ConvergenceWarning
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split

SEEDS = range(42, 47)
# The notebook's final cell used C=6866.49; alpha is 1/C in current scikit-learn.
ALPHA_2022 = 1 / 6866.488450042998


def _vectorizer() -> TfidfVectorizer:
    return TfidfVectorizer(max_features=5000, ngram_range=(2, 2))


def _score(X_train, y_train, X_test, y_test) -> tuple[float, float]:
    with warnings.catch_warnings():
        # The 2022 model stopped at 100 iterations too, so this is part of the replica.
        warnings.simplefilter("ignore", ConvergenceWarning)
        model = LogisticRegression(alpha=ALPHA_2022).fit(X_train, y_train)
    predicted = model.predict(X_test)
    return accuracy_score(y_test, predicted), f1_score(y_test, predicted, average="macro")


def as_published(texts, labels, seed: int) -> tuple[float, float]:
    X = _vectorizer().fit_transform(texts)
    X, y = SMOTE(random_state=seed).fit_resample(X, labels)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=seed)
    return _score(X_train, y_train, X_test, y_test)


def split_first(texts, labels, seed: int) -> tuple[float, float]:
    train, test, y_train, y_test = train_test_split(
        texts, labels, test_size=0.2, random_state=seed, stratify=labels
    )
    vectorizer = _vectorizer()
    X_train = vectorizer.fit_transform(train)
    X_train, y_train = SMOTE(random_state=seed).fit_resample(X_train, y_train)
    return _score(X_train, y_train, vectorizer.transform(test), y_test)


def run(raw, text_2022, cleaned) -> list[dict]:
    cleaned_text_2022 = text_2022.iloc[cleaned["row"]].reset_index(drop=True)
    steps = [
        ("2022 method: SMOTE, then split", as_published, text_2022, raw["label"]),
        ("Split first, SMOTE on training data only", split_first, text_2022, raw["label"]),
        ("Fix contradictory and repeated rows", split_first, cleaned_text_2022, cleaned["label"]),
        ("Keep stop words such as up and down", split_first, cleaned["text"], cleaned["label"]),
    ]
    rows = []
    for name, method, texts, labels in steps:
        scores = np.array(
            Parallel(n_jobs=-1)(delayed(method)(texts, labels, seed) for seed in SEEDS)
        )
        rows.append(
            {
                "step": name,
                "accuracy": scores[:, 0].mean(),
                "accuracy_sd": scores[:, 0].std(ddof=1),
                "macro_f1": scores[:, 1].mean(),
                "majority_accuracy": labels.value_counts(normalize=True).max(),
            }
        )
    return rows
