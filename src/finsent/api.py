"""Prediction API and demo page. Start it with `uvicorn finsent.api:app`."""

import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Literal

from fastapi import FastAPI, Request, Response
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Histogram, generate_latest
from pydantic import AfterValidator, BaseModel, Field

from finsent.predictor import MODEL_PATH, Predictor

STATIC = Path(__file__).parent / "static"
MAX_CHARACTERS = 500
Label = Literal["negative", "neutral", "positive"]

# Counts and scores only. The text people send is never stored or logged.
CLASSIFIED = Counter("finsent_sentences", "Sentences classified", ["label"])
CONFIDENCE = Histogram(
    "finsent_confidence",
    "Confidence in the predicted class, to spot a shift in live scores",
    buckets=[0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0],
)
UNKNOWN = Histogram(
    "finsent_unknown_word_share",
    "Share of words the model never saw in training",
    buckets=[0.0, 0.1, 0.2, 0.3, 0.5, 1.0],
)
LATENCY = Histogram("finsent_predict_seconds", "Time to answer one request")


def _has_letters(text: str) -> str:
    if not any(c.isalpha() for c in text):
        raise ValueError("write at least one word")
    return text


Sentence = Annotated[str, Field(max_length=MAX_CHARACTERS), AfterValidator(_has_letters)]


class Sentences(BaseModel):
    texts: list[Sentence] = Field(
        min_length=1,
        max_length=50,
        examples=[["Operating profit fell to EUR 30.2 mn from EUR 43.8 mn a year earlier"]],
    )


class Word(BaseModel):
    text: str
    push: dict[Label, float] = Field(
        description="How far the word moved each class's score, compared with the average class"
    )


class Prediction(BaseModel):
    label: Label
    confidence: float
    probabilities: dict[Label, float]
    unknown_word_share: float
    words: list[Word]


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.predictor = Predictor.load(Path(os.environ.get("MODEL_PATH", MODEL_PATH)))
    yield


app = FastAPI(
    title="Financial sentiment API",
    description="Classifies financial news and stock tweets. A learning project, not investment "
    "advice. [Code and evaluation](https://github.com/cerenkasap/financial_sentiment_analysis)",
    lifespan=lifespan,
)
app.mount("/static", StaticFiles(directory=STATIC), name="static")


@app.get("/", include_in_schema=False)
def home() -> FileResponse:
    return FileResponse(
        STATIC / "index.html",
        headers={
            "Content-Security-Policy": "default-src 'self'; img-src 'self' data:; "
            "base-uri 'none'; form-action 'self'; frame-ancestors 'self' https://*.cerenkasap.ca "
            "https://cerenkasap.ca",
            "Cache-Control": "no-cache",
        },
    )


@app.get("/health")
def health(request: Request) -> dict:
    return {
        "status": "ok",
        "version": os.environ.get("MODEL_VERSION", "local"),
        "model": request.app.state.predictor.metrics["model"],
        "test_macro_f1": request.app.state.predictor.metrics["test"]["macro_f1"],
    }


@app.get("/model")
def model(request: Request) -> dict:
    """The live model's version, training data and held-out test results."""
    version = os.environ.get("MODEL_VERSION", "local")
    return {"version": version} | request.app.state.predictor.metrics


@app.get("/metrics")
def metrics() -> Response:
    """Live metrics in the Prometheus format."""
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)


@app.post("/predict")
@LATENCY.time()
def predict(body: Sentences, request: Request) -> list[Prediction]:
    predictor: Predictor = request.app.state.predictor
    labels = predictor.labels
    predictions = []
    for text, row in zip(body.texts, predictor.probabilities(body.texts).tolist(), strict=True):
        words, pushes = predictor.word_pushes(text)
        best = max(range(len(labels)), key=row.__getitem__)
        predictions.append(
            Prediction(
                label=labels[best],
                confidence=row[best],
                probabilities=dict(zip(labels, row, strict=True)),
                unknown_word_share=predictor.unknown_share(text),
                words=[
                    Word(text=word, push=dict(zip(labels, push, strict=True)))
                    for word, push in zip(words, pushes.tolist(), strict=True)
                ],
            )
        )
    for p in predictions:
        CLASSIFIED.labels(p.label).inc()
        CONFIDENCE.observe(p.confidence)
        UNKNOWN.observe(p.unknown_word_share)
    return predictions
