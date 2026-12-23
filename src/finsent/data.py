"""Load the dataset and repair its duplicate and contradictory labels."""

from pathlib import Path

import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

ROOT = Path(__file__).resolve().parents[2]
RAW_CSV = ROOT / "data" / "financial_sentiment.csv"
CSV_2022 = ROOT / "archive" / "2022" / "financial_data_cleaned.csv"
LABELS = ["negative", "neutral", "positive"]
SEED = 42

# How to treat a sentence that appears once as negative and once as neutral.
CONFLICT_POLICIES = ("negative", "drop")


def normalise(text: pd.Series) -> pd.Series:
    """Key that ignores case, spacing and punctuation, used to spot repeated sentences."""
    return text.str.lower().str.replace(r"[^a-z0-9$%]+", " ", regex=True).str.strip()


def load_raw(path: Path = RAW_CSV) -> pd.DataFrame:
    return pd.read_csv(path).rename(columns={"Sentence": "text", "Sentiment": "label"})


def load_2022_text() -> pd.Series:
    """The 2022 preprocessed sentences, row for row with `load_raw`.

    Stop words were removed, and NLTK's list includes "up", "down", "above" and "below".
    """
    return pd.read_csv(CSV_2022)["Sentence"].fillna("")


def find_conflicts(raw: pd.DataFrame) -> pd.Series:
    """True for every row whose sentence also appears with a different label."""
    return raw.groupby(normalise(raw["text"]))["label"].transform("nunique") > 1


def clean(raw: pd.DataFrame, policy: str = "negative") -> pd.DataFrame:
    """Return one row per sentence with columns row, text, label, group, conflict, source.

    `row` is the position in the raw file.

    Every contradictory sentence in this dataset is a negative/neutral pair. The default
    policy keeps the negative label, and "drop" removes those sentences instead.
    """
    if policy not in CONFLICT_POLICIES:
        raise ValueError(f"policy must be one of {CONFLICT_POLICIES}, got {policy!r}")

    df = raw.assign(row=range(len(raw)), key=normalise(raw["text"]), conflict=find_conflicts(raw))
    pairs = df[df["conflict"]].groupby("key")["label"].agg(set)
    unexpected = pairs[pairs.map(lambda labels: labels != {"negative", "neutral"})]
    if len(unexpected):
        raise ValueError(f"{len(unexpected)} sentences have a conflict other than neg/neutral")

    if policy == "drop":
        df = df[~df["conflict"]].copy()
    else:
        df.loc[df["conflict"], "label"] = "negative"

    df = df.drop_duplicates("key").reset_index(drop=True)
    # Sentences that differ only in their figures must stay on the same side of a split.
    df["group"] = df["key"].str.replace(r"\d+", "0", regex=True)
    is_tweet = df["text"].str.contains(r"\$[A-Za-z]|https?:|@", regex=True)
    df["source"] = is_tweet.map({True: "tweet", False: "news"})
    return df[["row", "text", "label", "group", "conflict", "source"]]


def split(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Stratified 80/20 split that keeps near-identical sentences together."""
    folds = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    train_idx, test_idx = next(folds.split(df["text"], df["label"], df["group"]))
    return (
        df.iloc[train_idx].reset_index(drop=True),
        df.iloc[test_idx].reset_index(drop=True),
    )
