import pytest
from fastapi.testclient import TestClient

from finsent.api import MAX_CHARACTERS, STATIC, app


@pytest.fixture(scope="module")
def client(model_path):
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("MODEL_PATH", str(model_path))
        with TestClient(app) as client:
            yield client


def test_predict_explains_each_sentence(client):
    texts = ["Operating profit fell sharply", "Net sales rose 12 %"]
    body = client.post("/predict", json={"texts": texts}).json()
    assert [p["label"] for p in body] == ["negative", "positive"]
    first = body[0]
    assert sum(first["probabilities"].values()) == pytest.approx(1)
    assert first["confidence"] == max(first["probabilities"].values())
    assert " ".join(w["text"] for w in first["words"]) == texts[0]
    assert max(first["words"], key=lambda w: w["push"]["negative"])["text"] == "fell"


@pytest.mark.parametrize(
    "texts", [[], [""], ["12 % !!"], ["a" * (MAX_CHARACTERS + 1)], ["ok"] * 51]
)
def test_predict_rejects_invalid_input(client, texts):
    assert client.post("/predict", json={"texts": texts}).status_code == 422


def test_health_and_model_describe_what_is_running(client, predictor):
    assert client.get("/health").json()["status"] == "ok"
    body = client.get("/model").json()
    assert body["version"] == "local"
    assert body["test"] == predictor.metrics["test"]


def test_metrics_count_sentences(client):
    def negatives():
        lines = client.get("/metrics").text.splitlines()
        name = 'finsent_sentences_total{label="negative"}'
        return next((float(x.split()[-1]) for x in lines if x.startswith(name)), 0)

    before = negatives()
    client.post("/predict", json={"texts": ["Operating profit fell"] * 2})
    assert negatives() == before + 2


def test_page_and_its_files_are_served(client):
    page = client.get("/")
    assert "default-src 'self'" in page.headers["content-security-policy"]
    for file in STATIC.iterdir():
        if file.name != "index.html":
            assert f"/static/{file.name}" in page.text
            assert client.get(f"/static/{file.name}").status_code == 200


def test_examples_on_the_page_get_the_answers_they_promise(client):
    examples = {
        "Shares of the retailer jumped 8% after strong holiday sales": "positive",
        "The company will open a new office in Helsinki": "neutral",
        "$TSLA breaking out, going long": "positive",
        # The page shows this one as a known mistake.
        "Costs fell sharply": "negative",
    }
    page = client.get("/").text
    assert all(f'data-text="{text}"' in page for text in examples)
    body = client.post("/predict", json={"texts": list(examples)}).json()
    assert [p["label"] for p in body] == list(examples.values())
