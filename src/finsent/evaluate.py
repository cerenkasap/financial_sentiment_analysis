"""Compare models by cross-validation, then score the chosen one once on held-out data."""

import json

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score
from sklearn.model_selection import cross_val_predict

from finsent import audit, plots
from finsent.data import LABELS, ROOT, clean, find_conflicts, load_2022_text, load_raw, split
from finsent.models import FINAL_MODEL, TEXT_MODELS, embedding_head
from finsent.train import fit, folds, macro_f1, rounded, score

REPORTS = ROOT / "reports"


def cross_validate(model, X, train: pd.DataFrame, method: str = "predict"):
    return cross_val_predict(model, X, train["label"], cv=folds(train), n_jobs=-1, method=method)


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


def run(with_embeddings: bool = False) -> dict:
    raw = load_raw()
    conflicts = find_conflicts(raw)
    cleaned = clean(raw)
    train, test = split(cleaned)

    test_scores, predictions = score(fit(train), test)
    dropped_train, dropped_test = split(clean(raw, policy="drop"))
    dropped_scores, _ = score(fit(dropped_train), dropped_test)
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
