"""Small text helpers shared by the pipeline."""

import math
import re
import unicodedata

import pandas as pd
from bs4 import BeautifulSoup

_WS = re.compile(r"\s+")


def normalize(s) -> str:
    """Lowercase, strip, collapse inner whitespace (Unicode NFC first)."""
    if s is None or s is pd.NA or (isinstance(s, float) and math.isnan(s)):
        return ""
    s = unicodedata.normalize("NFC", str(s))
    return _WS.sub(" ", s.lower()).strip()


def html_to_text(html) -> str:
    """Visible text of an HTML fragment, whitespace collapsed."""
    if not html:
        return ""
    text = BeautifulSoup(str(html), "html.parser").get_text(" ")
    return _WS.sub(" ", text).strip()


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
