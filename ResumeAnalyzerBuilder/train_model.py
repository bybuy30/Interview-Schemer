import pickle
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from resume_ai.nlp_pipeline import preprocess_text

data = pd.read_csv("data/dataset.csv")
texts = [preprocess_text(text) for text in data["text"].astype(str).tolist()]
labels = data["intent"].astype(str).tolist()

vectorizer = TfidfVectorizer(ngram_range=(1, 2))
X = vectorizer.fit_transform(texts)

model = LogisticRegression(max_iter=1000)
model.fit(X, labels)

# Save
with open('models/intent_classifier.pkl', 'wb') as f:
    pickle.dump(model, f)
with open('models/vectorizer.pkl', 'wb') as f:
    pickle.dump(vectorizer, f)