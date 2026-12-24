"""The trained model as it is saved, released and served. Needs no training libraries."""

import re
from dataclasses import dataclass, field
from pathlib import Path

import joblib
import numpy as np

from finsent.explain import word_pushes

MODEL_PATH = Path("artifacts/model.joblib")


def softmax(scores: np.ndarray, temperature: float) -> np.ndarray:
    scaled = scores / temperature
    scaled = np.exp(scaled - scaled.max(axis=1, keepdims=True))
    return scaled / scaled.sum(axis=1, keepdims=True)


def unknown_share(vectorizer, text: str) -> float:
    """Share of the words in `text` that the word vectorizer never saw. Numbers don't count."""
    tokens = re.findall(vectorizer.token_pattern, text.lower())
    tokens = [t for t in tokens if any(c.isalpha() for c in t)]
    if not tokens:
        return 1.0
    return sum(t not in vectorizer.vocabulary_ for t in tokens) / len(tokens)


@dataclass
class Predictor:
    pipeline: object
    # Divides the scores before softmax, so that the confidence matches how often it is right.
    temperature: float
    metrics: dict = field(default_factory=dict)
    profile: dict = field(default_factory=dict)

    @property
    def labels(self) -> list[str]:
        return self.pipeline.classes_.tolist()

    def probabilities(self, texts: list[str]) -> np.ndarray:
        return softmax(self.pipeline.decision_function(texts), self.temperature)

    def unknown_share(self, text: str) -> float:
        return unknown_share(self.pipeline[0].transformer_list[0][1], text)

    def word_pushes(self, text: str) -> tuple[list[str], np.ndarray]:
        words, pushes = word_pushes(self.pipeline, text)
        return words, pushes / self.temperature

    def save(self, path: Path) -> None:
        # Plain data, so a saved model does not depend on where this class lives.
        joblib.dump(vars(self), path, compress=3)

    @classmethod
    def load(cls, path: Path = MODEL_PATH) -> "Predictor":
        return cls(**joblib.load(path))
