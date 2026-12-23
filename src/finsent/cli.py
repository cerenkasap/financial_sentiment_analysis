"""Command line: finsent evaluate | train | predict "sentence" ..."""

import argparse
import sys
from pathlib import Path

import joblib

from finsent.data import ROOT, clean, load_raw
from finsent.models import FINAL_MODEL, TEXT_MODELS

MODEL_PATH = ROOT / "models" / "finsent.joblib"


def train(path: Path = MODEL_PATH):
    df = clean(load_raw())
    model = TEXT_MODELS[FINAL_MODEL]().fit(df["text"], df["label"])
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, path)
    return model


def predict(sentences: list[str], path: Path = MODEL_PATH) -> list[dict]:
    model = joblib.load(path) if path.exists() else train(path)
    return [
        dict(zip(model.classes_, row.tolist(), strict=True))
        for row in model.predict_proba(sentences)
    ]


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="finsent", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    evaluate_cmd = commands.add_parser("evaluate", help="rebuild everything in reports/")
    evaluate_cmd.add_argument(
        "--embeddings", action="store_true", help="also compare MiniLM (83 MB download)"
    )
    commands.add_parser("train", help="fit the final model on all data and save it")
    predict_cmd = commands.add_parser("predict", help="classify sentences")
    predict_cmd.add_argument("sentences", nargs="*", help="read from stdin when omitted")
    args = parser.parse_args(argv)

    if args.command == "evaluate":
        from finsent.evaluate import run

        test = run(with_embeddings=args.embeddings)["test"]
        print(f"Test accuracy {test['accuracy']:.3f}, macro-F1 {test['macro_f1']:.3f}")
    elif args.command == "train":
        train()
        print(f"Saved {MODEL_PATH}")
    else:
        sentences = args.sentences or [line.strip() for line in sys.stdin if line.strip()]
        if not sentences:
            parser.error("give at least one sentence")
        for sentence, scores in zip(sentences, predict(sentences), strict=True):
            label = max(scores, key=scores.get)
            print(f"{label:<9}{scores[label]:.0%}  {sentence}")


if __name__ == "__main__":
    main()
