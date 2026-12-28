"""Split a prediction into the exact push that each word gave to each class.

The model is linear, so its score for a class is a sum with one term per word or character
n-gram. Every term is shared equally between the places where the n-gram occurs, and then
between the words it covers. No approximation is involved: the pushes plus the intercept add up
to the model's score.
"""

import re

import numpy as np


def _ngrams_by_word(analyzer_params: dict, text: str) -> list[tuple[str, list[int]]]:
    """Each n-gram in `text`, with the whitespace-separated words it covers.

    Follows scikit-learn's own "word" and "char_wb" analyzers.
    """
    low, high = analyzer_params["ngram_range"]
    found = []
    if analyzer_params["analyzer"] == "char_wb":
        for position, word in enumerate(text.lower().split()):
            padded = f" {word} "
            for n in range(low, high + 1):
                if n >= len(padded):  # a short word counts once, as a whole
                    found.append((padded, [position]))
                    break
                for start in range(len(padded) - n + 1):
                    found.append((padded[start : start + n], [position]))
        return found

    tokens, positions = [], []
    for position, word in enumerate(text.lower().split()):
        for token in re.findall(analyzer_params["token_pattern"], word):
            tokens.append(token)
            positions.append(position)
    for n in range(low, high + 1):
        for start in range(len(tokens) - n + 1):
            found.append((" ".join(tokens[start : start + n]), positions[start : start + n]))
    return found


def word_pushes(pipeline, text: str) -> tuple[list[str], np.ndarray]:
    """The words of `text`, and an array of shape (words, classes) with their pushes.

    Pushes are measured against the average class, so they add up to zero across classes.
    """
    union, classifier = pipeline[0], pipeline[-1]
    coefficients = classifier.coef_ - classifier.coef_.mean(axis=0)
    words = text.split()
    pushes = np.zeros((len(words), len(classifier.classes_)))

    offset = 0
    for _, vectorizer in union.transformer_list:
        vocabulary = vectorizer.vocabulary_
        values = vectorizer.transform([text])
        weights = dict(zip(values.indices.tolist(), values.data.tolist(), strict=True))
        places: dict[int, list[list[int]]] = {}
        for ngram, covered in _ngrams_by_word(vectorizer.get_params(), text):
            if ngram in vocabulary:
                places.setdefault(vocabulary[ngram], []).append(covered)
        for feature, occurrences in places.items():
            push = weights[feature] * coefficients[:, offset + feature] / len(occurrences)
            for covered in occurrences:
                for position in covered:
                    pushes[position] += push / len(covered)
        offset += len(vocabulary)
    return words, pushes
