import re
import string
import unicodedata

import nltk
import pandas as pd
from nltk.corpus import stopwords
from nltk.stem import SnowballStemmer
from nltk.tokenize import word_tokenize
from sklearn.preprocessing import LabelEncoder

nltk.download("stopwords")


DEFAULT_STEMMER = SnowballStemmer("english")

NEGATION_WORDS = {
    "no",
    "not",
    "nor",
    "never",
    "neither",
    "n't",
}

DEFAULT_STOPWORDS = set(stopwords.words("english")) - NEGATION_WORDS

SPECIAL_CHARACTERS = string.punctuation.replace("-", "")

SPECIAL_PATTERN = re.compile(f"[{re.escape(SPECIAL_CHARACTERS)}]")


def is_valid_text(text: str) -> bool:
    return (
        isinstance(text, str) and bool(text.strip()) and "\ufffd" not in text and any(char.isalpha() for char in text)
    )


def tokenize_text(text: str) -> list[str]:
    return word_tokenize(text, preserve_line=True)


def remove_special_characters(
    tokens: list[str],
    pattern: re.Pattern = SPECIAL_PATTERN,
) -> list[str]:
    cleaned = ["not" if token == "n't" else pattern.sub("", token) for token in tokens]

    return [token for token in cleaned if token]


def stem_text(
    tokens: list[str],
    stemmer=DEFAULT_STEMMER,
) -> list[str]:
    return [stemmer.stem(token) for token in tokens]


def remove_stopwords(
    tokens: list[str],
    stop_words: set[str] = DEFAULT_STOPWORDS,
) -> list[str]:
    return [token for token in tokens if token not in stop_words]


def text_clean(text: str) -> str:
    text = unicodedata.normalize("NFKC", text)
    text = text.strip().lower()
    text = text.replace("’", "'")
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"\s+", " ", text)
    text = text.replace("’", "'").strip()

    tokens = tokenize_text(text)
    tokens = remove_special_characters(tokens)
    tokens = remove_stopwords(tokens)
    tokens = stem_text(tokens)

    return " ".join(tokens)


def remove_invalid_samples(df: pd.DataFrame) -> pd.DataFrame:
    initial_size = len(df)

    df = df.dropna(subset=["text", "sentiment"])
    df = df[df["text"].apply(is_valid_text)]
    df = df[df["sentiment"].astype(str).str.strip().ne("")]
    df = df.reset_index(drop=True)

    print("\n=== Очистка данных ===")
    print(f"Изначальный размер: {initial_size}")
    print(f"Удалено текстов: {initial_size - len(df)}")
    print(f"Конечный размер: {len(df)}")

    return df


def remove_duplicates(df: pd.DataFrame) -> pd.DataFrame:
    initial_size = len(df)

    df = df[df.groupby("text_clean")["sentiment"].transform("nunique") == 1]

    conflicts_removed = initial_size - len(df)
    size_before_deduplication = len(df)

    df = df.drop_duplicates(subset=["text_clean"]).copy()

    print(f"Удалено конфликтующих записей: {conflicts_removed}")
    print(f"Удалено дубликатов: {size_before_deduplication - len(df)}")

    return df


def normalize_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    df["text_clean"] = df["text"].apply(text_clean)

    return df


def preprocess_dataset(df: pd.DataFrame) -> pd.DataFrame:
    df = remove_invalid_samples(df)
    df = normalize_dataframe(df)

    df = df[df["text_clean"].apply(is_valid_text)]

    df = remove_duplicates(df)

    df["word_count_clean"] = df["text_clean"].str.split().str.len()
    df["char_count"] = df["text_clean"].str.len()
    df["dollar_count"] = df["text_clean"].str.count("$")

    return df.reset_index(drop=True)


def encode_labels(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    encoder = LabelEncoder()
    df["label"] = encoder.fit_transform(df["sentiment"])
    return df
