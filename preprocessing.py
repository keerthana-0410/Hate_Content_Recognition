import re
import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer

def ensure_nltk_data():
    """Download the small NLTK resources needed by preprocessing."""
    try:
        stopwords.words("english")
    except LookupError:
        nltk.download("stopwords", quiet=True)

def preprocess_text(text: str) -> str:
    ensure_nltk_data()
    stop_words = set(stopwords.words("english")) | {"#ff", "ff", "rt"}
    stemmer = PorterStemmer()

    text = str(text)
    text = re.sub(r"\s+", " ", text)
    text = re.sub(r"@[\w\-]+", "", text)
    text = re.sub(
        r"http[s]?://(?:[a-zA-Z]|[0-9]|[$-_@.&+]|[!* ,]|(?:%[0-9a-fA-F]{2}))+",
        "",
        text,
    )
    text = re.sub(r"[^a-zA-Z]", " ", text)
    text = re.sub(r"\s+", " ", text).strip().lower()

    tokens = [stemmer.stem(word) for word in text.split() if word not in stop_words]
    return " ".join(tokens)
