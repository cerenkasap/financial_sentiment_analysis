"""Compare new sentences with the training data, using the population stability index (PSI).

PSI measures how much a distribution moved. Common reading: below 0.1 is stable, 0.1 to 0.25 is
worth watching, above 0.25 is a significant shift. Text has no columns to compare, so this
compares what can be measured on any sentence: its length, how many words are new to the model,
the predicted class and the confidence.
"""

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

from finsent.predictor import MODEL_PATH, Predictor

WATCH, ALERT = 0.1, 0.25
MIN_ROWS = 200  # PSI is mostly noise on fewer sentences.


def describe(texts: list[str], probabilities: np.ndarray, unknown: list[float], labels) -> dict:
    return {
        "words_per_sentence": [len(t.split()) for t in texts],
        "unknown_word_share": unknown,
        "predicted_class": [labels[i] for i in probabilities.argmax(axis=1)],
        "confidence": probabilities.max(axis=1).tolist(),
    }


def _shares(values: list, edges: list[float] | None) -> dict[str, float]:
    keys = values if edges is None else np.searchsorted(edges, values, side="right")
    names, counts = np.unique(np.asarray(keys).astype(str), return_counts=True)
    return dict(zip(names.tolist(), (counts / counts.sum()).tolist(), strict=True))


def build_profile(measures: dict[str, list]) -> dict:
    """Summarise the training data as shares per bin, so monitoring doesn't need the text."""
    profile = {}
    for name, values in measures.items():
        edges = None
        if not isinstance(values[0], str):
            edges = sorted(set(np.quantile(values, np.linspace(0.2, 0.8, 4)).tolist()))
        profile[name] = {"edges": edges, "shares": _shares(values, edges)}
    return profile


def psi(expected: dict[str, float], actual: dict[str, float], floor: float = 1e-3) -> float:
    total = 0.0
    for key in expected.keys() | actual.keys():
        e, a = max(expected.get(key, 0), floor), max(actual.get(key, 0), floor)
        total += (a - e) * np.log(a / e)
    return float(total)


def check(texts: list[str], predictor: Predictor) -> dict:
    measures = describe(
        texts,
        predictor.probabilities(texts),
        [predictor.unknown_share(t) for t in texts],
        predictor.labels,
    )
    values = {
        name: psi(ref["shares"], _shares(measures[name], ref["edges"]))
        for name, ref in predictor.profile.items()
    }
    worst = max(values.values())
    return {
        "rows": len(texts),
        "status": "alert" if worst > ALERT else "watch" if worst > WATCH else "stable",
        "psi": {k: round(v, 4) for k, v in sorted(values.items(), key=lambda kv: -kv[1])},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path, help="CSV file with new sentences")
    parser.add_argument("--column", default="Sentence", help="column that holds the text")
    parser.add_argument("--model", type=Path, default=MODEL_PATH)
    args = parser.parse_args()

    with args.data.open(newline="", encoding="utf-8") as file:
        texts = [row[args.column] for row in csv.DictReader(file)]
    texts = [t for t in texts if t.strip()]
    if len(texts) < MIN_ROWS:
        sys.exit(f"Need at least {MIN_ROWS} sentences for a reliable check, got {len(texts)}.")
    report = check(texts, Predictor.load(args.model))
    print(json.dumps(report, indent=2))
    if report["status"] == "alert":
        sys.exit("Significant drift: review the data before trusting new predictions.")


if __name__ == "__main__":
    main()
