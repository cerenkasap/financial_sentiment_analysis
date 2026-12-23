# Financial sentiment analysis

[![tests](https://github.com/cerenkasap/financial_sentiment_analysis/actions/workflows/tests.yml/badge.svg)](https://github.com/cerenkasap/financial_sentiment_analysis/actions/workflows/tests.yml)

Classifies financial news sentences and stock tweets as **negative**, **neutral** or **positive**.

**Result:** 80% accuracy and 0.77 macro-F1 on 1,064 held-out sentences. Always guessing the largest class gets 49%.

```console
$ finsent predict "Operating profit fell to EUR 30.2 mn from EUR 43.8 mn a year earlier" "The company will open a new office in Helsinki"
negative 99%  Operating profit fell to EUR 30.2 mn from EUR 43.8 mn a year earlier
neutral  93%  The company will open a new office in Helsinki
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
flowchart TD
    A["Raw data<br/>5,842 rows"] --> B["Repair labels and remove repeats<br/>5,319 sentences"]
    B --> C{"Grouped, stratified split"}
    C -->|"80%"| D["5-fold cross-validation<br/>compare 7 models"]
    C -->|"20%"| E["Held-out test set"]
    D --> F["Chosen model<br/>word + character TF-IDF<br/>and logistic regression"]
    F --> G["Test score<br/>with 95% intervals"]
    E --> G
    F --> H["Refit on all sentences"]
    H --> I["finsent predict"]
```

- Sentences that differ only in their figures stay on the same side of the split.
- Vectorizers are fitted inside each fold. Class weights replace SMOTE.
- `$TICKER` and `%` are kept as tokens.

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
- **It learns words, not meaning.** "Costs fell sharply" is scored 99% negative, because "fell" is usually bad news in this data.
- **Tweets are weaker than news:** 72% accuracy against 81%, from only 123 test tweets. Sarcasm and trading slang cause many of the errors.
- **Confidence is not calibrated.** Some wrong answers are above 95%. See [test_mistakes.csv](reports/test_mistakes.csv).

**The label repair is a judgement call.** I kept the negative label for the 514 contradictory sentences, because in a random sample of 45 about 40 describe clearly bad news, such as falling profits or layoffs. Dropping them instead gives 83% accuracy and 0.76 macro-F1, but removes most of the negative class. The full list is in [contradictory_sentences.csv](reports/contradictory_sentences.csv).

## Run it

Needs Python 3.12 or newer.

```bash
git clone https://github.com/cerenkasap/financial_sentiment_analysis
cd financial_sentiment_analysis
pip install -e ".[dev]"

finsent predict "Net sales rose 12 % to EUR 45 mn"   # trains on first use
finsent evaluate                                     # rebuilds reports/
pytest
```

To include the MiniLM rows in the comparison, run `pip install -e ".[embeddings]"` and then `finsent evaluate --embeddings`.

## Project layout

| Path | What it holds |
|---|---|
| `src/finsent/data.py` | Loading, label repair, grouped split |
| `src/finsent/models.py` | Candidate models |
| `src/finsent/audit.py` | Step-by-step rebuild of the 2022 result |
| `src/finsent/evaluate.py` | Cross-validation, test scores, reports |
| `src/finsent/cli.py` | The `finsent` command |
| `reports/` | Metrics, figures, mistakes, contradictory sentences |
| `archive/2022/` | Original notebooks and write-up |

## Next steps

- Fine-tune a transformer on the same split. [FinBERT](https://arxiv.org/abs/1908.10063) is the obvious comparison, but its public sentiment model was trained on Financial PhraseBank, so it has probably seen some of these test sentences.
- Calibrate the probabilities, so that low-confidence sentences can go to a person.

## Data and license

The data is the [Financial Sentiment Analysis](https://www.kaggle.com/sbhatti/financial-sentiment-analysis) set from Kaggle, which combines FiQA with [Financial PhraseBank](https://huggingface.co/datasets/takala/financial_phrasebank). PhraseBank is licensed CC BY-NC-SA 3.0, which does not allow commercial use. The MIT license here covers the code only.
