"""Small text helpers shared by the pipeline."""

import math
import re
import unicodedata
from html import unescape

import pandas as pd
from bs4 import BeautifulSoup

_WS = re.compile(r"\s+")


def normalize(s) -> str:
    """Lowercase, strip, collapse inner whitespace (Unicode NFC first)."""
    if s is None or s is pd.NA or (isinstance(s, float) and math.isnan(s)):
        return ""
    s = unicodedata.normalize("NFC", str(s))
    return _WS.sub(" ", s.lower()).strip()


def _is_missing(x) -> bool:
    return x is None or x is pd.NA or (isinstance(x, float) and math.isnan(x))


# The sentence Arbeitnow appends to every description, e.g. "Find more English
# Speaking Jobs in Germany on Arbeitnow" or "Find Jobs in France on Arbeitnow".
_FOOTER = re.compile(r"\s*\bFind\b[^.!?]{0,200}?\bon Arbeitnow\b\.?\s*$")
# The same footer in the raw HTML ("<p>Find <a ...>Jobs in Germany</a> on
# Arbeitnow</a>"), removed before parsing because broken markup earlier in a
# description can otherwise swallow the word "Find" into a tag.
_FOOTER_HTML = re.compile(r"<p>\s*Find\b(?:(?!<p>).){0,300}?\bon Arbeitnow\b(?:\s*</a>|\s*</p>)*\s*$",
                          re.DOTALL)


def html_to_text(html) -> str:
    """Visible text of an HTML fragment: tags removed, HTML entities unescaped
    (the API double-escapes some, e.g. "&amp;amp;"), whitespace collapsed, and
    the Arbeitnow footer sentence at the end removed."""
    if _is_missing(html) or not str(html).strip():
        return ""
    html = _FOOTER_HTML.sub("", str(html))
    text = BeautifulSoup(html, "html.parser").get_text(" ")
    text = _WS.sub(" ", unescape(text)).strip()
    return _FOOTER.sub("", text).strip()


def count_list_items(html) -> int:
    """Number of <li> elements in an HTML fragment."""
    if _is_missing(html) or not str(html).strip():
        return 0
    return len(BeautifulSoup(str(html), "html.parser").find_all("li"))


_WORD = re.compile(r"[^\W\d_]+")
_DE_STOP = {"und", "der", "die", "das", "mit", "für", "wir", "sie", "ist", "bei", "auf", "oder",
            "ein", "eine"}
_EN_STOP = {"and", "the", "with", "for", "we", "you", "is", "at", "on", "or", "a", "an", "our"}


def detect_language(text) -> str:
    """"de" if German stopwords outnumber English ones, else "en" (a tie gives "en")."""
    words = _WORD.findall(normalize(text))
    de = sum(w in _DE_STOP for w in words)
    en = sum(w in _EN_STOP for w in words)
    return "de" if de > en else "en"


# Required years of experience. A number 1-15 (not part of a longer number such
# as 2007), optionally "+" or a range "3-5" / "3–5" / "3 bis 5" (the first number
# is taken), followed within 3 tokens by a year word; an experience word must
# appear within 60 characters of the match. Number words (three, drei) are NOT
# handled.
_YEARS = re.compile(
    r"(?<![\d.,])(\d{1,2})(?![\d])"                      # the number
    r"(?:\s*\+)?"                                         # 3+
    r"(?:\s*(?:-|–|—|bis|to)\s*\d{1,2}(?!\d)\s*\+?)?"    # 3-5, 3–5, 3 bis 5
    r"(?:\W+\w+){0,2}?\W+"                                # up to 2 tokens in between
    r"(?:years?|yrs|jahre?n?)(?!\w)",
    re.IGNORECASE)
_EXPERIENCE = re.compile(r"experience|erfahrung", re.IGNORECASE)


def extract_years_experience(text) -> list[int]:
    """Required years of experience mentioned in the text, in order of appearance."""
    if _is_missing(text):
        return []
    text = str(text)
    found = []
    for m in _YEARS.finditer(text):
        n = int(m.group(1))
        if not 1 <= n <= 15:
            continue
        window = text[max(0, m.start() - 60): m.end() + 60]
        if _EXPERIENCE.search(window):
            found.append(n)
    return found


def count_cues(text, phrases) -> int:
    """Number of DISTINCT phrases present (case-insensitive, word boundaries)."""
    if _is_missing(text):
        return 0
    text = str(text)
    n = 0
    for p in phrases:
        body = r"\s+".join(re.escape(w) for w in p.split())
        if re.search(rf"(?<!\w){body}(?!\w)", text, re.IGNORECASE):
            n += 1
    return n


def phrase_pattern(term: str, *, left: bool = True, right: bool = False) -> str:
    """Regex source for a phrase.

    Spaces and hyphens inside the term match any run of spaces/hyphens or
    nothing. ``left``/``right`` require a word boundary on that side. Lookarounds
    are used instead of ``\\b`` so terms that start or end with a non-word
    character (``c#``, ``.net``) still work.
    """
    parts = [re.escape(p) for p in re.split(r"[\s\-]+", term.strip()) if p]
    body = r"[\s\-]*".join(parts)
    if left:
        body = r"(?<!\w)" + body
    if right:
        body = body + r"(?!\w)"
    return body
