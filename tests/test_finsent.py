import pandas as pd
import pytest

from finsent import cli
from finsent.data import LABELS, clean, load_2022_text, load_raw, normalise, split
from finsent.evaluate import bootstrap_interval, macro_f1
from finsent.models import FINAL_MODEL, TEXT_MODELS


@pytest.fixture(scope="module")
def raw():
    return load_raw()


@pytest.fixture(scope="module")
def cleaned(raw):
    return clean(raw)


def frame(*rows):
    return pd.DataFrame(rows, columns=["text", "label"])


def test_contradiction_becomes_one_negative_row():
    df = clean(frame(("Profit fell .", "neutral"), ("Profit fell.", "negative")))
    assert df["label"].tolist() == ["negative"]
    assert df["conflict"].tolist() == [True]


def test_drop_policy_removes_contradictions():
    rows = frame(("Profit fell", "neutral"), ("Profit fell", "negative"), ("Up", "positive"))
    assert clean(rows, policy="drop")["text"].tolist() == ["Up"]


def test_unexpected_contradiction_is_an_error():
    with pytest.raises(ValueError, match="other than"):
        clean(frame(("Profit rose", "neutral"), ("Profit rose", "positive")))


def test_unknown_policy_is_an_error():
    with pytest.raises(ValueError, match="policy"):
        clean(frame(("a", "neutral")), policy="guess")


def test_dataset_matches_the_documented_counts(raw, cleaned):
    assert len(raw) == 5842
    assert len(cleaned) == 5319
    assert cleaned["conflict"].sum() == 514
    assert normalise(cleaned["text"]).is_unique


def test_2022_text_lines_up_with_the_raw_rows(raw):
    text = load_2022_text()
    assert len(text) == len(raw)
    assert text[0].startswith("geosolutions") and "GeoSolutions" in raw["text"][0]


def test_no_sentence_crosses_the_split(cleaned):
    train, test = split(cleaned)
    assert len(train) + len(test) == len(cleaned)
    assert not set(train["group"]) & set(test["group"])
    assert set(test["label"]) == set(LABELS)


@pytest.mark.parametrize("name", TEXT_MODELS)
def test_models_fit_on_raw_sentences(name, cleaned):
    sample = cleaned.groupby("label").head(40)
    model = TEXT_MODELS[name]().fit(sample["text"], sample["label"])
    assert set(model.predict(sample["text"])) <= set(LABELS)


def test_final_model_beats_the_baseline(cleaned):
    """Catches a change that quietly breaks the model. The floor is well under the result."""
    train, test = split(cleaned)
    model = TEXT_MODELS[FINAL_MODEL]().fit(train["text"], train["label"])
    assert macro_f1(test["label"], model.predict(test["text"])) > 0.70


def test_bootstrap_interval_contains_the_score():
    y = ["negative", "neutral", "positive"] * 30
    predicted = y[:80] + ["neutral"] * 10
    low, high = bootstrap_interval(y, predicted, macro_f1, rounds=200)
    assert low <= macro_f1(y, predicted) <= high


def test_cli_trains_once_and_predicts(tmp_path, monkeypatch, capsys):
    path = tmp_path / "model.joblib"
    monkeypatch.setattr(cli.predict, "__defaults__", (path,))
    cli.main(["predict", "Operating profit fell to EUR 2 mn from EUR 5 mn"])
    assert path.exists()
    assert capsys.readouterr().out.startswith("negative")
