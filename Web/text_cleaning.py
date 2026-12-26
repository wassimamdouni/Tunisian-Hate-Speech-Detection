"""Text cleaning shared by the training notebook and the web app.

Both must import this module, so that a comment typed in the app is cleaned
exactly like the training data. The exported model refers to `clean_text` by
name: keep this file next to the app, and retrain if you change the cleaning.
"""
import re
import unicodedata

_URL_OR_MENTION = re.compile(r"https?://\S+|www\.\S+|@\w+")
_DIACRITICS_AND_TATWEEL = re.compile("[\u0610-\u061a\u064b-\u065f\u0670\u0640]")
_ALEF_VARIANTS = re.compile("[\u0622\u0623\u0625\u0671]")
_REPEATED_CHAR = re.compile(r"(.)\1{2,}")
_NOT_WORD = re.compile(r"[\W_]+")
_STANDALONE_NUMBER = re.compile(r"\b\d+\b")


def clean_text(text):
    """Normalise one comment. Latin text and Arabizi digits (3, 7, 9...) are kept."""
    # NFKC turns Arabic display forms into ordinary letters.
    text = unicodedata.normalize("NFKC", str(text)).lower()
    text = _URL_OR_MENTION.sub(" ", text)
    text = _DIACRITICS_AND_TATWEEL.sub("", text)
    text = _ALEF_VARIANTS.sub("\u0627", text)
    text = text.replace("\u0649", "\u064a")  # alef maqsura -> ya
    text = _NOT_WORD.sub(" ", text)  # punctuation, emojis, underscores
    text = _STANDALONE_NUMBER.sub(" ", text)
    text = _REPEATED_CHAR.sub(r"\1", text)
    return " ".join(text.split())


def has_content(cleaned):
    """True if a cleaned comment has at least one word of two or more letters."""
    return any(sum(c.isalpha() for c in word) >= 2 for word in cleaned.split())
