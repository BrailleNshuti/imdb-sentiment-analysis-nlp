"""Small, testable preprocessing and split helpers for the IMDb experiment."""

import re
import numpy as np
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

SEED = 42
DATASET_ID = "stanfordnlp/imdb"
DATASET_REVISION = "e6281661ce1c48d982bc483cf8a173c1bbeb5d31"
MODEL_ID = "distilbert/distilbert-base-uncased-finetuned-sst-2-english"
MODEL_REVISION = "714eb0fa89d2f80546fda750413ed43d93601a13"
# Preserve explicit negation and selected meaningful sentiment tokens.
STOP_WORDS = ENGLISH_STOP_WORDS - {
    "not", "no", "nor", "never", "without", "nothing", "nobody", "none",
    "neither", "noone", "nowhere", "empty", "sincere", "serious", "cry",
}


def preprocess(text):
    """Normalize common negated contractions before tokenization and stop words."""
    text = re.sub(r"</?[a-z][a-z0-9:-]*(?:\s+[^<>]*?)?\s*/?>", " ", text.lower().replace("\u2019", "'"))
    for contraction, expanded in {
        "can't": "can not", "won't": "will not", "shan't": "shall not",
        "cannot": "can not",
    }.items():
        text = re.sub(r"\b" + contraction + r"\b", expanded, text)
    text = re.sub(r"n't\b", " not", text)
    return " ".join(
        token for token in re.findall(r"[a-z]+", text)
        if len(token) > 1 and token not in STOP_WORDS
    )


def stratified_split(labels, validation_size=0.1, seed=SEED):
    """Return original row indices; never concatenate official train and test."""
    indices = np.arange(len(labels))
    train, validation = train_test_split(
        indices, test_size=validation_size, stratify=labels, random_state=seed
    )
    assert not set(train).intersection(validation)
    assert set(train).union(validation) == set(indices)
    return train, validation


def stratified_subset(indices, labels, size, seed=SEED):
    """Sample training indices only, stratified by their labels."""
    indices = np.asarray(indices)
    if size == len(indices):
        return indices.copy()
    selected, _ = train_test_split(
        indices, train_size=size, stratify=np.asarray(labels)[indices],
        random_state=seed
    )
    return selected


def fit_features(train_texts, evaluation_texts, max_features=5000):
    """Fit vocabulary and IDF on train exclusively; transform evaluation text."""
    vec = TfidfVectorizer(max_features=max_features, dtype=np.float32)
    train_features = vec.fit_transform(train_texts)
    return vec, train_features, vec.transform(evaluation_texts)


def metrics(y_true, y_pred):
    """Return binary metrics with positive class explicitly defined as 1."""
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision_positive": float(precision_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "recall_positive": float(recall_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "f1_positive": float(f1_score(y_true, y_pred, pos_label=1, zero_division=0)),
    }


def binary_transformer_labels(outputs):
    """Convert explicit sentiment labels; reject unknown labels rather than count as negative."""
    mapping = {"NEGATIVE": 0, "POSITIVE": 1}
    result = []
    for value in outputs:
        label = value.get("label") if isinstance(value, dict) else None
        if not isinstance(label, str) or label not in mapping:
            raise ValueError("Transformer output must have a POSITIVE or NEGATIVE label.")
        result.append(mapping[label])
    return np.asarray(result, dtype=int)
