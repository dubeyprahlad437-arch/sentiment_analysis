import re
from html import unescape

def clean_text(text: str) -> str:
    """Basic review cleaning while preserving negation words such as not/no/never."""
    text = unescape(str(text))
    text = re.sub(r"<br\s*/?>", " ", text, flags=re.IGNORECASE)
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)
    text = re.sub(r"[^A-Za-z\s']", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip().lower()
