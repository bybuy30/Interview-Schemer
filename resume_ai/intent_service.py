import os
import pickle
from typing import List, Tuple

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from resume_ai.nlp_pipeline import preprocess_text

LABELS = ["skills", "projects", "education", "experience", "languages", "hobbies", "contact"]


class IntentService:
    def __init__(self, model_path: str, vectorizer_path: str, training_path: str):
        self.model_path = model_path
        self.vectorizer_path = vectorizer_path
        self.training_path = training_path
        self.model: LogisticRegression | None = None
        self.vectorizer: TfidfVectorizer | None = None
        self._bootstrap()

    def _bootstrap(self) -> None:
        os.makedirs(os.path.dirname(self.model_path), exist_ok=True)
        if os.path.exists(self.model_path) and os.path.exists(self.vectorizer_path):
            with open(self.model_path, "rb") as model_file:
                self.model = pickle.load(model_file)
            with open(self.vectorizer_path, "rb") as vectorizer_file:
                self.vectorizer = pickle.load(vectorizer_file)
            return
        self._train_default_model()

    def _load_training_data(self) -> Tuple[List[str], List[str]]:
        frame = pd.read_csv(self.training_path)
        texts = [preprocess_text(value) for value in frame["text"].astype(str).tolist()]
        labels = frame["intent"].astype(str).tolist()
        return texts, labels

    def _train_default_model(self) -> None:
        texts, labels = self._load_training_data()
        self.vectorizer = TfidfVectorizer(ngram_range=(1, 2))
        matrix = self.vectorizer.fit_transform(texts)
        self.model = LogisticRegression(max_iter=1000)
        self.model.fit(matrix, labels)
        with open(self.model_path, "wb") as model_file:
            pickle.dump(self.model, model_file)
        with open(self.vectorizer_path, "wb") as vectorizer_file:
            pickle.dump(self.vectorizer, vectorizer_file)

    def classify(self, text: str) -> str:
        if not self.model or not self.vectorizer:
            return "unknown"
        processed = preprocess_text(text)
        prediction = self.model.predict(self.vectorizer.transform([processed]))[0]
        return prediction if prediction in LABELS else "unknown"
