"""Command line: finsent evaluate | train | predict "sentence" ..."""

import argparse
import sys
from pathlib import Path

from finsent.predictor import MODEL_PATH, Predictor


def load_or_train(path: Path) -> Predictor:
    if not path.exists():
        from finsent.train import run

        print("No saved model yet, training one first", file=sys.stderr)
        run(path.parent)
    return Predictor.load(path)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="finsent", description=__doc__)
    parser.add_argument("--model", type=Path, default=MODEL_PATH)
    commands = parser.add_subparsers(dest="command", required=True)
    evaluate_cmd = commands.add_parser("evaluate", help="rebuild everything in reports/")
    evaluate_cmd.add_argument(
        "--embeddings", action="store_true", help="also compare MiniLM (83 MB download)"
    )
    commands.add_parser("train", help="fit, calibrate, test and save the final model")
    predict_cmd = commands.add_parser("predict", help="classify sentences")
    predict_cmd.add_argument("sentences", nargs="*", help="read from stdin when omitted")
    args = parser.parse_args(argv)

    if args.command == "evaluate":
        from finsent.evaluate import run

        test = run(with_embeddings=args.embeddings)["test"]
        print(f"Test accuracy {test['accuracy']:.3f}, macro-F1 {test['macro_f1']:.3f}")
    elif args.command == "train":
        from finsent.train import run

        test = run(args.model.parent).metrics["test"]
        print(
            f"Saved {args.model}: accuracy {test['accuracy']:.3f}, macro-F1 {test['macro_f1']:.3f}"
        )
    else:
        sentences = args.sentences or [line.strip() for line in sys.stdin if line.strip()]
        if not sentences:
            parser.error("give at least one sentence")
        predictor = load_or_train(args.model)
        for sentence, row in zip(sentences, predictor.probabilities(sentences), strict=True):
            print(f"{predictor.labels[row.argmax()]:<9}{row.max():.0%}  {sentence}")


if __name__ == "__main__":
    main()
