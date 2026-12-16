"""Headline clean-up for the small model. Kept in its own file so the saved model can be reloaded."""
import re


def mark_moves(title: str) -> str:
    """Lowercase a headline and turn signed percentages into words.

    TF-IDF ignores signs, so "+9.5%" and "-9.5%" would look the same. They become
    "pctup" and "pctdown". Other numbers become "num", since exact values rarely repeat.
    """
    text = title.lower()
    text = re.sub(r"(?<!\w)\+\s?\d[\d.,]*\s?%", " pctup ", text)
    text = re.sub(r"(?<!\w)[-−–]\s?\d[\d.,]*\s?%", " pctdown ", text)
    return re.sub(r"\d[\d.,]*", " num ", text)
