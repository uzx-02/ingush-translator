import re
import unicodedata

# Matches common ASCII/Cyrillic lookalikes adjacent to Cyrillic letters
PALOCHKA_RE = re.compile(r"(?<=[А-Яа-яЁё])[Il1ӏІ\|]|[Il1ӏІ\|](?=[А-Яа-яЁё])")
EMPTY_PARENS_RE = re.compile(r"\(\s*[,;:\-\s]*\)")


def normalize_ingush(text: str) -> str:
    """Normalize Unicode to NFC and repair palochka (Ӏ) lookalikes."""
    text = unicodedata.normalize("NFC", str(text))
    text = PALOCHKA_RE.sub("Ӏ", text)
    return re.sub(r"\s+", " ", text).strip()


def clean_wiki_text(text: str) -> str:
    """Strip combining stress marks and empty parentheses from Wikipedia text."""
    text = str(text).replace("\u0301", "")
    text = EMPTY_PARENS_RE.sub("", text)
    return re.sub(r"\s+", " ", text).strip()