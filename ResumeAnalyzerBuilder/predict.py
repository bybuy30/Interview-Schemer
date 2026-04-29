import pickle

from resume_ai.nlp_pipeline import preprocess_text

model = pickle.load(open("models/intent_classifier.pkl", "rb"))
vectorizer = pickle.load(open("models/vectorizer.pkl", "rb"))


def predict_intent(text):
    vec = vectorizer.transform([preprocess_text(text)])
    return model.predict(vec)[0]
