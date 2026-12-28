import copy

import numpy as np
import pytest

from finsent.drift import check, psi
from finsent.gate import failures

GOOD = {
    "test": {
        "macro_f1": 0.77,
        "calibration_error": 0.02,
        "per_class": {"negative": {"recall": 0.64}},
    },
    "holdout_drift": {"status": "stable"},
}


def changed(macro_f1=0.77, recall=0.64, calibration=0.02, drift="stable"):
    metrics = copy.deepcopy(GOOD)
    metrics["test"] |= {"macro_f1": macro_f1, "calibration_error": calibration}
    metrics["test"]["per_class"]["negative"]["recall"] = recall
    metrics["holdout_drift"]["status"] = drift
    return metrics


def test_gate_passes_an_equal_or_first_model():
    assert failures(GOOD, None) == []
    assert failures(GOOD, GOOD) == []
    assert failures(changed(macro_f1=0.75), GOOD) == []


@pytest.mark.parametrize(
    ("candidate", "released", "reason"),
    [
        (changed(macro_f1=0.70), None, "below the minimum"),
        (changed(recall=0.50), None, "negative recall"),
        (changed(calibration=0.2), None, "calibration"),
        (changed(drift="alert"), None, "held-out"),
        (changed(macro_f1=0.73), GOOD, "macro-F1 fell"),
        (changed(recall=0.555), GOOD, "negative recall fell"),
    ],
)
def test_gate_blocks_a_worse_model(candidate, released, reason):
    problems = failures(candidate, released)
    assert len(problems) == 1
    assert reason in problems[0]


def test_the_real_model_passes_the_gate(predictor):
    assert failures(predictor.metrics, None) == []


def test_word_pushes_add_up_to_the_score(predictor, raw):
    awkward = ["a  I'm $TSLA -5% down down x\tb!", "İstanbul ça va", "% $ up"]
    classifier = predictor.pipeline[-1]
    intercept = (classifier.intercept_ - classifier.intercept_.mean()) / predictor.temperature
    for text in raw["text"].head(50).tolist() + awkward:
        score = predictor.pipeline.decision_function([text])[0] / predictor.temperature
        words, pushes = predictor.word_pushes(text)
        assert len(words) == len(pushes)
        assert pushes.sum(axis=0) + intercept == pytest.approx(score - score.mean())


def test_similar_sentences_do_not_alert(predictor):
    assert predictor.metrics["holdout_drift"]["status"] == "stable"


def test_only_tweets_alert(predictor, cleaned):
    tweets = cleaned.loc[cleaned["source"] == "tweet", "text"].tolist()
    assert check(tweets, predictor)["status"] == "alert"


def test_another_topic_alerts_on_unknown_words(predictor):
    recipes = ["Whisk the eggs, fold in the flour and simmer the sauce gently"] * 200
    report = check(recipes, predictor)
    assert report["status"] == "alert"
    assert report["psi"]["unknown_word_share"] > 0.25


def test_psi():
    assert psi({"a": 0.5, "b": 0.5}, {"a": 0.5, "b": 0.5}) == 0
    assert np.isfinite(psi({"a": 1.0}, {"b": 1.0}))
