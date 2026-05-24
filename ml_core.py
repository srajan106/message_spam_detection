"""
Core ML pipeline: load data, train SVM + ANN, save/load artifacts, predict.
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.svm import SVC

BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models"
ARTIFACT_PATH = MODELS_DIR / "spam_models.joblib"
METRICS_PATH = MODELS_DIR / "metrics.json"

STOPWORDS = {
    "i", "me", "my", "myself", "we", "our", "ours", "ourselves", "you", "your",
    "yours", "yourself", "yourselves", "he", "him", "his", "himself", "she", "her",
    "hers", "herself", "it", "its", "itself", "they", "them", "their", "theirs",
    "themselves", "what", "which", "who", "whom", "this", "that", "these", "those",
    "am", "is", "are", "was", "were", "be", "been", "being", "have", "has", "had",
    "having", "do", "does", "did", "doing", "a", "an", "the", "and", "but", "if",
    "or", "because", "as", "until", "while", "of", "at", "by", "for", "with",
    "about", "against", "between", "into", "through", "during", "before", "after",
    "above", "below", "to", "from", "up", "down", "in", "out", "on", "off", "over",
    "under", "again", "further", "then", "once", "here", "there", "when", "where",
    "why", "how", "all", "both", "each", "few", "more", "most", "other", "some",
    "such", "no", "nor", "not", "only", "own", "same", "so", "than", "too", "very",
    "s", "t", "can", "will", "just", "don", "should", "now",
}


def clean_text(text: str) -> str:
    text = text.lower()
    text = re.sub(r"http\S+|www\.\S+", " ", text)
    text = re.sub(r"[^a-z\s]", " ", text)
    tokens = [t for t in text.split() if t not in STOPWORDS and len(t) > 2]
    return " ".join(tokens)


def load_dataset(filepath: str | Path = "spam.csv") -> pd.DataFrame:
    filepath = Path(filepath)
    if not filepath.is_absolute():
        filepath = BASE_DIR / filepath

    if filepath.exists():
        try:
            df = pd.read_csv(filepath, encoding="latin-1")
            if "v1" in df.columns:
                df = df[["v1", "v2"]].copy()
            else:
                df = df[["label", "message"]].copy()
            df.columns = ["label", "message"]
            return df
        except Exception:
            pass
        try:
            df = pd.read_csv(
                filepath, sep="\t", header=None,
                names=["label", "message"], encoding="latin-1",
            )
            return df
        except Exception:
            pass

    rng = np.random.default_rng(0)
    spam_templates = [
        "WINNER! You have been selected for a FREE prize. Call {} now!",
        "Congratulations! Claim your ${}0 reward today. Text STOP to opt out.",
        "URGENT: Your account will be suspended. Verify at http://fake-{}.com",
        "You are entitled to a £{} cash refund. Reply YES to claim.",
        "FREE entry in our weekly competition. Text WIN to 8{}4.",
    ]
    ham_templates = [
        "Hey, are you coming to the meeting at {}?",
        "Can you pick up some milk on the way home? Thanks {}.",
        "I'll be there in about {} minutes.",
        "Happy birthday {}! Hope you have a great day.",
        "The project deadline has been moved to {}.",
    ]
    n_ham, n_spam = 3500, 1500
    hams = [t.format(rng.integers(1, 99)) for t in rng.choice(ham_templates, n_ham)]
    spams = [t.format(rng.integers(1, 99)) for t in rng.choice(spam_templates, n_spam)]
    return pd.DataFrame({
        "label": ["ham"] * n_ham + ["spam"] * n_spam,
        "message": hams + spams,
    }).sample(frac=1, random_state=42).reset_index(drop=True)


def _metrics_dict(name: str, y_test, y_pred) -> dict[str, Any]:
    cm = confusion_matrix(y_test, y_pred)
    return {
        "name": name,
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "precision": float(precision_score(y_test, y_pred, pos_label=1, zero_division=0)),
        "recall": float(recall_score(y_test, y_pred, pos_label=1, zero_division=0)),
        "f1": float(f1_score(y_test, y_pred, pos_label=1, zero_division=0)),
        "confusion_matrix": {
            "tn": int(cm[0, 0]),
            "fp": int(cm[0, 1]),
            "fn": int(cm[1, 0]),
            "tp": int(cm[1, 1]),
        },
    }


def _top_spam_features(model: SVC, vectorizer: TfidfVectorizer, cleaned: str, n: int = 5) -> list[str]:
    """Return top TF-IDF terms pushing toward spam (linear SVM weights)."""
    if not hasattr(model, "coef_"):
        tokens = cleaned.split()
        return tokens[:n] if tokens else []

    x = vectorizer.transform([cleaned])
    coef = model.coef_[0]
    indices = x.nonzero()[1]
    if len(indices) == 0:
        return []

    vocab = vectorizer.get_feature_names_out()
    scores = [(vocab[i], float(coef[0, i] * x[0, i])) for i in indices]
    scores.sort(key=lambda t: t[1], reverse=True)
    return [term for term, s in scores[:n] if s > 0]


def train_models(
    data_path: str | Path = "spam.csv",
    force: bool = False,
) -> dict[str, Any]:
    """Train SVM + ANN, evaluate on hold-out set, save artifacts."""
    if ARTIFACT_PATH.exists() and METRICS_PATH.exists() and not force:
        return load_models()

    df = load_dataset(data_path)
    df["cleaned"] = df["message"].apply(clean_text)

    le = LabelEncoder()
    df["label_enc"] = le.fit_transform(df["label"])

    X_train_raw, X_test_raw, y_train, y_test = train_test_split(
        df["cleaned"], df["label_enc"],
        test_size=0.20, random_state=42, stratify=df["label_enc"],
    )

    vectorizer = TfidfVectorizer(
        max_features=5000,
        ngram_range=(1, 2),
        sublinear_tf=True,
    )
    X_train = vectorizer.fit_transform(X_train_raw)
    X_test = vectorizer.transform(X_test_raw)

    svm_model = SVC(kernel="linear", C=1.0, probability=True, random_state=42)
    svm_model.fit(X_train, y_train)

    ann_model = MLPClassifier(
        hidden_layer_sizes=(256, 128),
        activation="relu",
        solver="adam",
        alpha=1e-4,
        batch_size=64,
        max_iter=50,
        learning_rate_init=1e-3,
        early_stopping=True,
        validation_fraction=0.1,
        n_iter_no_change=5,
        random_state=42,
    )
    ann_model.fit(X_train, y_train)

    svm_pred = svm_model.predict(X_test)
    ann_pred = ann_model.predict(X_test)

    svm_metrics = _metrics_dict("SVM", y_test, svm_pred)
    ann_metrics = _metrics_dict("ANN", y_test, ann_pred)

    dataset_info = {
        "rows": len(df),
        "ham": int((df["label"] == "ham").sum()),
        "spam": int((df["label"] == "spam").sum()),
        "source": "spam.csv" if (BASE_DIR / "spam.csv").exists() else "synthetic",
        "train_size": len(X_train_raw),
        "test_size": len(X_test_raw),
        "vocab_size": len(vectorizer.vocabulary_),
    }

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    artifact = {
        "vectorizer": vectorizer,
        "svm": svm_model,
        "ann": ann_model,
        "label_encoder": le,
    }
    joblib.dump(artifact, ARTIFACT_PATH)

    metrics_payload = {
        "svm": svm_metrics,
        "ann": ann_metrics,
        "dataset": dataset_info,
    }
    with open(METRICS_PATH, "w", encoding="utf-8") as f:
        json.dump(metrics_payload, f, indent=2)

    return {"artifact": artifact, "metrics": metrics_payload}


def load_models() -> dict[str, Any]:
    if not ARTIFACT_PATH.exists():
        return train_models(force=True)

    artifact = joblib.load(ARTIFACT_PATH)
    metrics = {}
    if METRICS_PATH.exists():
        with open(METRICS_PATH, encoding="utf-8") as f:
            metrics = json.load(f)
    return {"artifact": artifact, "metrics": metrics}


def predict_message(text: str, artifact: dict | None = None) -> dict[str, Any]:
    if artifact is None:
        loaded = load_models()
        artifact = loaded["artifact"]

    vectorizer = artifact["vectorizer"]
    svm_model = artifact["svm"]
    ann_model = artifact["ann"]

    cleaned = clean_text(text)
    X = vectorizer.transform([cleaned])

    svm_pred = int(svm_model.predict(X)[0])
    ann_pred = int(ann_model.predict(X)[0])
    svm_prob = float(svm_model.predict_proba(X)[0][1])
    ann_prob = float(ann_model.predict_proba(X)[0][1])

    svm_features = _top_spam_features(svm_model, vectorizer, cleaned)

    return {
        "cleaned": cleaned,
        "svm": {
            "label": "spam" if svm_pred == 1 else "ham",
            "spam_probability": svm_prob,
            "is_spam": svm_pred == 1,
            "top_features": svm_features,
        },
        "ann": {
            "label": "spam" if ann_pred == 1 else "ham",
            "spam_probability": ann_prob,
            "is_spam": ann_pred == 1,
        },
    }


def get_metrics() -> dict[str, Any]:
    loaded = load_models()
    return loaded.get("metrics", {})
