"""Decide whether a newly trained model may be released.

Compares the candidate's held-out metrics with fixed limits and with the released model's metrics.
"""

import argparse
import json
import sys
from pathlib import Path

MIN_MACRO_F1 = 0.72
MIN_NEGATIVE_RECALL = 0.55
MAX_CALIBRATION_ERROR = 0.08
# Smaller drops than these are within the noise of a test set of about 1,000 sentences,
# of which about 170 are negative.
MACRO_F1_TOLERANCE = 0.03
NEGATIVE_RECALL_TOLERANCE = 0.08


def failures(candidate: dict, released: dict | None) -> list[str]:
    test = candidate["test"]
    macro_f1, recall = test["macro_f1"], test["per_class"]["negative"]["recall"]
    problems = []
    if macro_f1 < MIN_MACRO_F1:
        problems.append(f"macro-F1 {macro_f1:.3f} is below the minimum of {MIN_MACRO_F1}")
    if recall < MIN_NEGATIVE_RECALL:
        problems.append(f"negative recall {recall:.3f} is below {MIN_NEGATIVE_RECALL}")
    if test["calibration_error"] > MAX_CALIBRATION_ERROR:
        problems.append(
            f"calibration error {test['calibration_error']:.3f} is above {MAX_CALIBRATION_ERROR}"
        )
    if candidate["holdout_drift"]["status"] == "alert":
        problems.append("the held-out sentences do not resemble the training sentences")
    if released:
        old = released["test"]
        old_recall = old["per_class"]["negative"]["recall"]
        if macro_f1 < old["macro_f1"] - MACRO_F1_TOLERANCE:
            problems.append(f"macro-F1 fell from {old['macro_f1']:.3f} to {macro_f1:.3f}")
        if recall < old_recall - NEGATIVE_RECALL_TOLERANCE:
            problems.append(f"negative recall fell from {old_recall:.3f} to {recall:.3f}")
    return problems


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate", type=Path, default=Path("artifacts/metrics.json"))
    parser.add_argument(
        "--released", help="metrics.json of the released model, or - to read it from stdin"
    )
    args = parser.parse_args()

    candidate = json.loads(args.candidate.read_text())
    released = None
    if args.released:
        text = sys.stdin.read() if args.released == "-" else Path(args.released).read_text()
        released = json.loads(text) if text.strip() else None

    print("Compared with:", "the released model" if released else "fixed limits only")
    print(f"macro-F1 {candidate['test']['macro_f1']:.3f}")
    if problems := failures(candidate, released):
        raise SystemExit("Not released: " + "; ".join(problems))
    print("Passed")


if __name__ == "__main__":
    main()
