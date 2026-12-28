# Data and model license

`financial_sentiment.csv` is the [Financial Sentiment Analysis](https://www.kaggle.com/sbhatti/financial-sentiment-analysis) set from Kaggle. It combines FiQA with [Financial PhraseBank](https://huggingface.co/datasets/takala/financial_phrasebank):

> P. Malo, A. Sinha, P. Korhonen, J. Wallenius and P. Takala (2014). Good debt or bad debt: Detecting semantic orientations in economic texts. *Journal of the Association for Information Science and Technology*, 65(4).

Financial PhraseBank is licensed under [CC BY-NC-SA 3.0](https://creativecommons.org/licenses/by-nc-sa/3.0/): credit the authors, use it for non-commercial purposes only, and share adaptations under the same license.

**Trained models.** It is not settled whether a trained model counts as an adaptation of its training data. To be safe, the models and Docker images released from this repository are also shared under CC BY-NC-SA 3.0. The MIT license covers the code only.

**Changes.** The CSV file is unchanged. During training, 514 sentences that carry both a negative and a neutral label are kept once, as negative, and repeated sentences are removed.
