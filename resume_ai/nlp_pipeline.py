import re
from typing import List

import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer


nltk.download("stopwords", quiet=True)
nltk.download("wordnet", quiet=True)

LEMMATIZER = WordNetLemmatizer()
STOP_WORDS = set(stopwords.words("english"))


def clean_text(text: str) -> str:
    normalized = text.lower().strip()
    normalized = re.sub(r"\bi'm\b", "i am", normalized)
    normalized = re.sub(r"\bcan't\b", "cannot", normalized)
    normalized = re.sub(r"\bwon't\b", "will not", normalized)
    cleaned = re.sub(r"[^\w\s]", " ", normalized)
    return re.sub(r"\s+", " ", cleaned)


def tokenize(text: str) -> List[str]:
    return clean_text(text).split()


def preprocess_text(text: str) -> str:
    tokens = tokenize(text)
    normalized = [LEMMATIZER.lemmatize(token) for token in tokens if token not in STOP_WORDS]
    return " ".join(normalized)
