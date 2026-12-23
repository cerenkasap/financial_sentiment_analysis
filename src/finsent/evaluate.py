"""Compare models by cross-validation, then score the chosen one once on held-out data."""

import json

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import StratifiedGroupKFold, cross_val_predict

from finsent import audit, plots
from finsent.data import LABELS, ROOT, SEED, clean, find_conflicts, load_2022_text, load_raw, split
from finsent.models import FINAL_MODEL, TEXT_MODELS, embedding_head

REPORTS = ROOT / "reports"


def macro_f1(y, predicted) -> float:
    return f1_score(y, predicted, average="macro")


def cross_validate(model, X, train: pd.DataFrame, method: str = "predict"):
    folds = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    splits = list(folds.split(train["text"], train["label"], train["group"]))
    return cross_val_predict(model, X, train["label"], cv=splits, n_jobs=-1, method=method)


def bootstrap_interval(y, predicted, metric, rounds: int = 1000) -> list[float]:
    """95% interval from resampling the test sentences."""
    rng = np.random.default_rng(SEED)
    y, predicted = np.asarray(y), np.asarray(predicted)
    draws = rng.integers(0, len(y), size=(rounds, len(y)))
    return np.percentile([metric(y[i], predicted[i]) for i in draws], [2.5, 97.5]).tolist()


def compare_models(train: pd.DataFrame, with_embeddings: bool) -> list[dict]:
    y = train["label"]
    rows = []

    def add(name, predicted):
        rows.append(
            {
                "model": name,
                "accuracy": accuracy_score(y, predicted),
                "macro_f1": macro_f1(y, predicted),
            }
        )

    for name, build in TEXT_MODELS.items():
        add(name, cross_validate(build(), train["text"], train))

    if with_embeddings:
        from finsent.embeddings import embed

        vectors = embed(train["text"].tolist())
        add("MiniLM embeddings", cross_validate(embedding_head(), vectors, train))
        blend = cross_validate(embedding_head(), vectors, train, "predict_proba")
        blend += cross_validate(TEXT_MODELS[FINAL_MODEL](), train["text"], train, "predict_proba")
        add(f"{FINAL_MODEL} + MiniLM", np.array(LABELS)[blend.argmax(axis=1)])
    return rows


def score_on_test(train: pd.DataFrame, test: pd.DataFrame) -> tuple[dict, pd.DataFrame]:
    model = TEXT_MODELS[FINAL_MODEL]().fit(train["text"], train["label"])
    result = test.assign(
        predicted=model.predict(test["text"]),
        confidence=model.predict_proba(test["text"]).max(axis=1),
    )
    y, predicted = result["label"], result["predicted"]
    summary = {
        "sentences": len(test),
        "accuracy": accuracy_score(y, predicted),
        "accuracy_ci95": bootstrap_interval(y, predicted, accuracy_score),
        "macro_f1": macro_f1(y, predicted),
        "macro_f1_ci95": bootstrap_interval(y, predicted, macro_f1),
        "majority_accuracy": (y == train["label"].mode()[0]).mean(),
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
        "accuracy_on_repaired_labels": (
            (result["label"] == result["predicted"])[result["conflict"]].mean()
        ),
        "accuracy_on_other_labels": (
            (result["label"] == result["predicted"])[~result["conflict"]].mean()
        ),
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


def run(with_embeddings: bool = False) -> dict:
    raw = load_raw()
    conflicts = find_conflicts(raw)
    cleaned = clean(raw)
    train, test = split(cleaned)

    test_scores, predictions = score_on_test(train, test)
    dropped_scores, _ = score_on_test(*split(clean(raw, policy="drop")))
    metrics = rounded(
        {
            "data": {
                "raw_rows": len(raw),
                "raw_labels": raw["label"].value_counts().to_dict(),
                "contradictory_sentences": int(cleaned["conflict"].sum()),
                "raw_negatives_that_are_contradictory": float(
                    conflicts[raw["label"] == "negative"].mean()
                ),
                "clean_rows": len(cleaned),
                "clean_labels": cleaned["label"].value_counts().to_dict(),
                "train_rows": len(train),
                "test_rows": len(test),
            },
            "audit_of_2022_result": audit.run(raw, load_2022_text(), cleaned),
            "cross_validation": compare_models(train, with_embeddings),
            "final_model": FINAL_MODEL,
            "test": test_scores,
            "test_if_contradictions_are_dropped": {
                k: dropped_scores[k]
                for k in ("sentences", "accuracy", "macro_f1", "majority_accuracy", "per_class")
            },
        }
    )

    (REPORTS / "figures").mkdir(parents=True, exist_ok=True)
    (REPORTS / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    repaired = cleaned.loc[cleaned["conflict"], ["row", "text"]]
    repaired.to_csv(REPORTS / "contradictory_sentences.csv", index=False)
    mistakes = predictions[predictions["label"] != predictions["predicted"]]
    mistakes.sort_values("confidence", ascending=False)[
        ["text", "label", "predicted", "confidence", "source"]
    ].round(3).to_csv(REPORTS / "test_mistakes.csv", index=False)
    plots.draw_all(metrics, REPORTS / "figures")
    return metrics
