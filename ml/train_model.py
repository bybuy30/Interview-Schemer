import os
import pickle
from pathlib import Path

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report

from resume_ai.nlp_pipeline import preprocess_text


BASE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = BASE_DIR.parent
DATASET_PATH = PROJECT_ROOT / "data" / "dataset.csv"
MODEL_PATH = BASE_DIR / "intent_classifier.pkl"
LEGACY_MODEL_PATH = BASE_DIR / "model.pkl"
VECTORIZER_PATH = BASE_DIR / "vectorizer.pkl"

TEST_INPUTS = [
    "I worked at Amazon",
    "I know Python and ML",
    "prepare me for interview",
    "I like playing cricket",
]


def load_dataset() -> pd.DataFrame:
    data = pd.read_csv(DATASET_PATH)
    required_columns = {"text", "intent"}
    if not required_columns.issubset(data.columns):
        raise ValueError(f"Dataset must contain columns: {required_columns}")
    return data.dropna(subset=["text", "intent"]).reset_index(drop=True)


def train_intent_model() -> None:
    data = load_dataset()
    print(f"Loaded dataset with {len(data)} samples across {data['intent'].nunique()} intents.")
    print("Intent distribution:")
    print(data["intent"].value_counts().sort_index().to_string())

    processed_texts = [preprocess_text(text) for text in data["text"].astype(str).tolist()]
    labels = data["intent"].astype(str).tolist()

    vectorizer = TfidfVectorizer(ngram_range=(1, 2))
    X = vectorizer.fit_transform(processed_texts)

    model = LogisticRegression(max_iter=1000, class_weight="balanced")
    model.fit(X, labels)

    with open(MODEL_PATH, "wb") as model_file:
        pickle.dump(model, model_file)
    with open(LEGACY_MODEL_PATH, "wb") as legacy_model_file:
        pickle.dump(model, legacy_model_file)
    with open(VECTORIZER_PATH, "wb") as vectorizer_file:
        pickle.dump(vectorizer, vectorizer_file)

    predictions = model.predict(X)
    print("\nTraining set classification report:")
    print(classification_report(labels, predictions, zero_division=0))

    print("Sample predictions:")
    for sample in TEST_INPUTS:
        transformed = vectorizer.transform([preprocess_text(sample)])
        predicted_intent = model.predict(transformed)[0]
        print(f"- {sample!r} -> {predicted_intent}")

    print(f"\nSaved model to {MODEL_PATH}")
    print(f"Saved compatibility model to {LEGACY_MODEL_PATH}")
    print(f"Saved vectorizer to {VECTORIZER_PATH}")


if __name__ == "__main__":
    train_intent_model()
