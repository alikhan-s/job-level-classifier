"""Text of a posting as model input (Final stage).

The Final adds the posting text as a new source of information: the `title` and
the cleaned `description_text` columns of jobs_main.csv. Both come from the same
Arbeitnow API snapshot as every other column and are linked to the same rows by
`id`, so the objects and the saved split do not change.

Before any model sees the text, contact details are masked: e-mail addresses,
web links and phone numbers become the placeholder words EMAIL, URL and PHONE.
Reasons: (1) privacy -- some employers put the phone number of a recruiter in the
ad (README, "Source check"), and a model must not learn individual contacts;
(2) such strings are unique per company and would only help a model to memorise
companies. Everything else is kept as written by the employer (German or English).
"""

import re

import pandas as pd

from src.text_utils import _is_missing

_WS = re.compile(r"\s+")
EMAIL = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")
URL = re.compile(r"(?:https?://|www\.)\S+", re.IGNORECASE)
# A phone number starts with "+" or "0" and has at least 8 digits, possibly
# separated by spaces, slashes, dots, dashes or brackets: "+49 (0)30 123 456-7",
# "030 / 1234567". Salaries ("45.000 - 55.000") and years do not start with 0 or +.
PHONE = re.compile(r"(?<![\w+.,])(?:\+|0)\d(?:[\s/().-]{0,3}\d){7,}")


def mask_contacts(text) -> str:
    """Replace e-mail addresses, links and phone numbers by EMAIL, URL and PHONE."""
    if _is_missing(text):
        return ""
    text = EMAIL.sub(" EMAIL ", str(text))
    text = URL.sub(" URL ", text)
    text = PHONE.sub(" PHONE ", text)
    return _WS.sub(" ", text).strip()


def clean_title(title) -> str:
    return mask_contacts(title)


def clean_description(text) -> str:
    return mask_contacts(text)


def text_frame(df: pd.DataFrame) -> pd.DataFrame:
    """The two text columns used by every text model, cleaned, with the row index of df."""
    return pd.DataFrame({
        "title": df["title"].map(clean_title),
        "description_text": df["description_text"].map(clean_description),
    }, index=df.index)


def contact_counts(df: pd.DataFrame) -> pd.DataFrame:
    """How many titles / descriptions contain each kind of contact detail (a check, not a feature)."""
    out = {}
    for col in ["title", "description_text"]:
        s = df[col].fillna("").astype(str)
        out[col] = {"e-mail": int(s.str.contains(EMAIL).sum()),
                    "link": int(s.str.contains(URL).sum()),
                    "phone": int(s.str.contains(PHONE).sum())}
    return pd.DataFrame(out)


def clean_texts(X: pd.DataFrame) -> pd.DataFrame:
    """Pipeline step: the cleaned title and description of every row (other columns are dropped).

    Used as the first step of every text model, so the saved model applies exactly the same
    cleaning to new input in the app as to the training rows.
    """
    return pd.DataFrame({
        "title": [clean_title(t) for t in X["title"]],
        "description_text": [clean_description(t) for t in X["description_text"]],
    }, index=X.index)
