# Financial sentiment analysis

[![CI](https://github.com/cerenkasap/financial_sentiment_analysis/actions/workflows/ci.yml/badge.svg?branch=master)](https://github.com/cerenkasap/financial_sentiment_analysis/actions/workflows/ci.yml)

Classifies financial news sentences and stock tweets as **negative**, **neutral** or **positive**.

**Result:** 80% accuracy and 0.77 macro-F1 on 1,064 held-out sentences. Always guessing the largest class gets 49%.

A small web page shows how the model reads a headline, word by word:

![The demo page reading a headline](docs/demo.png)

```console
$ finsent predict "Operating profit fell to EUR 30.2 mn from EUR 43.8 mn a year earlier" "The company will open a new office in Helsinki"
negative 100%  Operating profit fell to EUR 30.2 mn from EUR 43.8 mn a year earlier
neutral  95%  The company will open a new office in Helsinki
```

## Why I rebuilt it

The first version (2022) reported 66% accuracy. When I went back to check that number, it did not hold up. Scored fairly, the same model got **43%, worse than always answering "neutral"** (54%).

![Accuracy after each fix](reports/figures/audit.png)

Three problems were behind it:

1. **Data leakage.** TF-IDF and SMOTE were fitted on every row before the train/test split. The test set was artificially balanced and contained synthetic sentences built from training data.
2. **Contradictory labels.** 514 sentences appear twice, once as negative and once as neutral. That affects 60% of all negative rows, so no model could learn the class properly.
3. **Lost signal.** Stop-word removal deleted "up", "down", "above" and "below". In finance those words often carry the sentiment: "EUR 4.0 mn, *down* from EUR 4.9 mn".

Each bar is the mean of five random splits, using the 2022 model throughout. The better features below account for the rest of the improvement.

## How it works

```mermaid
flowchart TB
    P([Data or code changes on master]) --> A["Repair labels, remove repeats<br/>5,842 rows to 5,319 sentences"]
    A --> C{"Grouped, stratified split"}
    C -->|"80%"| F["Word + character TF-IDF<br/>and logistic regression"]
    F --> T["Calibrate confidence on<br/>out-of-fold scores"]
    C -->|"20% held out"| E["Score once"]
    T --> E
    E --> G{"Quality gate"}
    G -->|worse| X["Stop: keep the<br/>released model"]
    G -->|passes| V[("Versioned release:<br/>model, metrics, image")]
    V -.->|metrics to beat| G
    V --> S["FastAPI in Docker"]
    S --> W["Demo page"]
    S --> L["Live metrics<br/>GET /metrics"]
    V --> D["Drift check of<br/>new sentences"]
```

- Sentences that differ only in their figures stay on the same side of the split.
- Vectorizers are fitted inside each fold. Class weights replace SMOTE.
- `$TICKER` and `%` are kept as tokens.
- The released model is the one that was scored. It is not refitted on the test sentences.

**The word highlights are exact.** The model is linear, so its score is a sum with one term per n-gram. [`explain.py`](src/finsent/explain.py) shares each term between the words it covers. A test checks that the shares add up to the model's score.

## MLOps

| Need | How it works here |
|---|---|
| Retraining | [`release-model.yml`](.github/workflows/release-model.yml) retrains when data, code or dependencies change on `master`, or on request |
| Quality gate | [`gate.py`](src/finsent/gate.py) stops the release if macro-F1, negative recall or calibration misses a fixed limit, or if macro-F1 or negative recall falls clearly below the released model |
| Versioning | Each release holds the model, its metrics and the hash of its training data, with a matching Docker image |
| Rollback | Deploy an earlier version. `GET /health` shows which version is live |
| Drift | [`drift.py`](src/finsent/drift.py) compares new sentences with the training data on length, unknown words, predicted class and confidence. It exits with an error on a significant shift |
| Live monitoring | `GET /metrics` reports request times, predicted classes, confidence and unknown words in the Prometheus format. The text itself is never stored |

Pull requests run the same build and gate, so a worse model is caught before it is merged.

**Choices and limits**

- GitHub Releases acts as the model registry because it needs no server.
- There is no feed of new labeled sentences, so retraining starts from changes in the repository, not from a schedule.
- The gate compares scores from each model's own test set. If the data changes, the two sets differ, so it allows for small drops.
- Nothing collects the live metrics or sends alerts yet.

## Model comparison

Five-fold cross-validation on the training data, sorted by macro-F1, which weights the three classes equally:

| Model | Accuracy | Macro-F1 |
|---|---:|---:|
| Words + characters + MiniLM embeddings | 0.819 | 0.800 |
| **Words + characters (chosen)** | **0.791** | **0.764** |
| MiniLM embeddings | 0.775 | 0.758 |
| Words | 0.769 | 0.730 |
| Naive Bayes | 0.735 | 0.664 |
| Bigrams only (2022 features) | 0.672 | 0.626 |
| Majority class | 0.490 | 0.219 |

Adding [MiniLM](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) sentence embeddings gains about 3 points of accuracy. I kept the simpler model because it trains in seconds on a CPU and needs no 83 MB download. If accuracy mattered most, I would ship the combination.

## Test results

| | Score | 95% interval |
|---|---:|---:|
| Accuracy | 0.796 | 0.772 to 0.821 |
| Macro-F1 | 0.766 | 0.737 to 0.793 |

<img src="reports/figures/confusion_matrix.png" alt="Confusion matrix on the test set" width="420">

**Where it fails**

- **Negative news is the hardest class.** It finds 64% of negative sentences, and calls 20% of them positive.
- **It learns words, not meaning.** "Costs fell sharply" is scored 98% negative, because "fell" is usually bad news in this data.
- **Tweets are weaker than news:** 72% accuracy against 81%, from only 123 test tweets. Sarcasm and trading slang cause many of the errors.
- **It can be confidently wrong.** Confidence is close to accuracy on average, with a calibration error of 1.7 points, but some wrong answers are still above 95%. See [test_mistakes.csv](reports/test_mistakes.csv).

**The label repair is a judgement call.** I kept the negative label for the 514 contradictory sentences, because in a random sample of 45 about 40 describe clearly bad news, such as falling profits or layoffs. Dropping them instead gives 83% accuracy and 0.76 macro-F1, but removes most of the negative class. The full list is in [contradictory_sentences.csv](reports/contradictory_sentences.csv).

## Run it

You need [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/cerenkasap/financial_sentiment_analysis
cd financial_sentiment_analysis
uv sync --all-extras

uv run finsent train                    # about 30 seconds on 4 cores
uv run finsent predict "Net sales rose 12 % to EUR 45 mn"
uv run uvicorn finsent.api:app          # demo at localhost:8000, API docs at /docs
uv run python -m finsent.gate           # checks the model against the release limits
uv run python -m finsent.drift new.csv  # needs a Sentence column and 200 rows
uv run finsent evaluate --embeddings    # rebuilds reports/
uv run pytest
```

To use Docker instead, run `docker build -t finsent .` and then `docker run -p 8000:8000 finsent`. The image trains the model while it builds.

To put a release online, run [`deploy/deploy.sh`](deploy/deploy.sh) on a server that already runs [Book Finder](https://github.com/cerenkasap/book-finder). It shares that server's HTTPS proxy and can deploy an older version to roll back.

## Project layout

| Path | What it holds |
|---|---|
| `src/finsent/data.py` | Loading, label repair, grouped split |
| `src/finsent/models.py` | Candidate models |
| `src/finsent/audit.py` | Step-by-step rebuild of the 2022 result |
| `src/finsent/train.py` | Training, calibration and the held-out score |
| `src/finsent/evaluate.py` | Model comparison and reports |
| `src/finsent/api.py`, `static/` | API and demo page |
| `src/finsent/gate.py`, `drift.py` | Release gate and drift check |
| `src/finsent/cli.py` | The `finsent` command |
| `reports/` | Metrics, figures, mistakes, contradictory sentences |
| `archive/2022/` | Original notebooks and write-up |

## Next steps

- Fine-tune a transformer on the same split. [FinBERT](https://arxiv.org/abs/1908.10063) is the obvious comparison, but its public sentiment model was trained on Financial PhraseBank, so it has probably seen some of these test sentences.
- Send low-confidence sentences to a person, and use their labels to retrain.

## Data and license

The data is the [Financial Sentiment Analysis](https://www.kaggle.com/sbhatti/financial-sentiment-analysis) set from Kaggle, which combines FiQA with [Financial PhraseBank](https://huggingface.co/datasets/takala/financial_phrasebank). PhraseBank is licensed CC BY-NC-SA 3.0, which does not allow commercial use. The released models and Docker images are shared under the same license. The MIT license covers the code only. See [data/README.md](data/README.md).
