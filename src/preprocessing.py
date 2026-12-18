
import re
import html
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS


def clean_text(text):
    text = html.unescape(str(text))
    text = text.lower()
    text = re.sub(r"<.*?>", " ", text)
    text = re.sub(r"http\S+|www\S+", " ", text)
    text = re.sub(r"[^a-z\s]", " ", text)

    words = text.split()

    # Keep negation words because they affect sentiment
    keep_words = {"no", "not", "nor", "never"}
    words = [
        word for word in words
        if word not in ENGLISH_STOP_WORDS or word in keep_words
    ]

    return " ".join(words)
