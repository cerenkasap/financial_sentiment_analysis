"""Train the final model, calibrate it, and score it once on held-out sentences.

The saved model is exactly the one that was scored. It is not refitted on the test sentences.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.optimize import minimize_scalar
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    log_loss,
)
from sklearn.model_selection import StratifiedGroupKFold

from finsent.data import LABELS, RAW_CSV, SEED, clean, load_raw, split
from finsent.drift import build_profile, check, describe
from finsent.models import FINAL_MODEL, TEXT_MODELS
from finsent.predictor import Predictor, softmax, unknown_share


def macro_f1(y, predicted) -> float:
    return f1_score(y, predicted, average="macro")


def folds(train: pd.DataFrame) -> list:
    splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    return list(splitter.split(train["text"], train["label"], train["group"]))


def bootstrap_interval(y, predicted, metric, rounds: int = 1000) -> list[float]:
    """95% interval from resampling the test sentences."""
    rng = np.random.default_rng(SEED)
    y, predicted = np.asarray(y), np.asarray(predicted)
    draws = rng.integers(0, len(y), size=(rounds, len(y)))
    return np.percentile([metric(y[i], predicted[i]) for i in draws], [2.5, 97.5]).tolist()


def calibration_error(correct, confidence, bins: int = 10) -> float:
    """Expected calibration error: the average gap between confidence and accuracy."""
    correct, confidence = np.asarray(correct, dtype=float), np.asarray(confidence)
    bin_of = np.minimum((confidence * bins).astype(int), bins - 1)
    return float(
        sum(
            (bin_of == b).mean() * abs(correct[bin_of == b].mean() - confidence[bin_of == b].mean())
            for b in np.unique(bin_of)
        )
    )


def _score_fold(train: pd.DataFrame, fit_rows, held_rows) -> tuple[np.ndarray, list[float]]:
    fit, held = train.iloc[fit_rows], train.iloc[held_rows]
    pipeline = TEXT_MODELS[FINAL_MODEL]().fit(fit["text"], fit["label"])
    words = pipeline[0].transformer_list[0][1]
    return pipeline.decision_function(held["text"]), [unknown_share(words, t) for t in held["text"]]


def fit(train: pd.DataFrame) -> Predictor:
    """Fit on all training rows. Temperature and drift profile come from out-of-fold scores."""
    splits = folds(train)
    results = Parallel(n_jobs=-1)(delayed(_score_fold)(train, a, b) for a, b in splits)
    scores, unknown = np.zeros((len(train), len(LABELS))), np.zeros(len(train))
    for (_, held), (fold_scores, fold_unknown) in zip(splits, results, strict=True):
        scores[held], unknown[held] = fold_scores, fold_unknown

    temperature = minimize_scalar(
        lambda t: log_loss(train["label"], softmax(scores, t), labels=LABELS),
        bounds=(0.1, 10),
        method="bounded",
    ).x
    measures = describe(
        train["text"].tolist(), softmax(scores, temperature), unknown.tolist(), LABELS
    )
    return Predictor(
        pipeline=TEXT_MODELS[FINAL_MODEL]().fit(train["text"], train["label"]),
        temperature=float(temperature),
        profile=build_profile(measures),
    )


def score(predictor: Predictor, test: pd.DataFrame) -> tuple[dict, pd.DataFrame]:
    probabilities = predictor.probabilities(test["text"].tolist())
    uncalibrated = predictor.pipeline.predict_proba(test["text"]).max(axis=1)
    result = test.assign(
        predicted=np.array(predictor.labels)[probabilities.argmax(axis=1)],
        confidence=probabilities.max(axis=1),
    )
    y, predicted = result["label"], result["predicted"]
    correct = y == predicted
    summary = {
        "sentences": len(test),
        "accuracy": accuracy_score(y, predicted),
        "accuracy_ci95": bootstrap_interval(y, predicted, accuracy_score),
        "macro_f1": macro_f1(y, predicted),
        "macro_f1_ci95": bootstrap_interval(y, predicted, macro_f1),
        "calibration_error": calibration_error(correct, result["confidence"]),
        "calibration_error_before": calibration_error(correct, uncalibrated),
        "majority_accuracy": float((y == y.mode()[0]).mean()),
        "per_class": {
            label: scores
            for label, scores in classification_report(y, predicted, output_dict=True).items()
            if label in LABELS
        },
        "confusion_matrix": confusion_matrix(y, predicted, labels=LABELS).tolist(),
        "by_source": {
            source: {
                "sentences": len(part),
                "accuracy": accuracy_score(part["label"], part["predicted"]),
                "macro_f1": macro_f1(part["label"], part["predicted"]),
            }
            for source, part in result.groupby("source")
        },
        "accuracy_on_repaired_labels": float(correct[result["conflict"]].mean()),
        "accuracy_on_other_labels": float(correct[~result["conflict"]].mean()),
    }
    return summary, result


def rounded(value, digits: int = 4):
    if isinstance(value, dict):
        return {k: rounded(v, digits) for k, v in value.items()}
    if isinstance(value, list):
        return [rounded(v, digits) for v in value]
    if isinstance(value, float):
        return round(float(value), digits)
    return value


def run(artifacts: Path = Path("artifacts"), data: Path = RAW_CSV) -> Predictor:
    train, test = split(clean(load_raw(data)))
    predictor = fit(train)
    test_scores, _ = score(predictor, test)
    predictor.metrics = rounded(
        {
            "model": FINAL_MODEL,
            "data_sha256": hashlib.sha256(data.read_bytes()).hexdigest(),
            "rows": {"train": len(train), "test": len(test)},
            "temperature": predictor.temperature,
            "test": test_scores,
            "holdout_drift": check(test["text"].tolist(), predictor),
        }
    )
    artifacts.mkdir(parents=True, exist_ok=True)
    predictor.save(artifacts / "model.joblib")
    # The copy beside the model lets the release gate judge exactly the model it ships with.
    (artifacts / "metrics.json").write_text(json.dumps(predictor.metrics, indent=2) + "\n")
    return predictor


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifacts", type=Path, default=Path("artifacts"))
    parser.add_argument("--data", type=Path, default=RAW_CSV)
    args = parser.parse_args()
    print(json.dumps(run(args.artifacts, args.data).metrics, indent=2))


if __name__ == "__main__":
    main()
