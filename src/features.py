"""Hand-made features for the modelling dataset (no TF-IDF, no embeddings).

build_features(df) returns one row per posting, indexed by id, with exactly the
columns listed in FEATURE_SPECS (plus "source" only when the data contain more
than one source). Nothing else may be a feature: job_types, labels and
collection fields are checked by assert_allowed_features().

Inputs used per posting: remote, location, company_name, tags, created_at
(unix seconds), title and description_html (or an already cleaned
description_text).
"""

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

from src import config
from src.leakage import is_level_tag
from src.text_utils import (count_cues, count_list_items, detect_language,
                            extract_years_experience, html_to_text, normalize)

# (name, group, type, definition)
FEATURE_SPECS = [
    ("remote", "A metadata", "binary", "1 if the posting is marked remote, else 0"),
    ("city", "A metadata", "categorical",
     "location text before the first comma, stripped; spelling variants mapped to one German "
     "name (config.CITY_ALIASES, e.g. Munich -> München); empty values and markers that are "
     "not places (Germany, Remote, Homeoffice, Hybrid, ...; config.NON_PLACE_CITY_VALUES) -> "
     "\"unspecified\""),
    ("company", "A metadata", "categorical", "company_name, stripped"),
    ("primary_tag", "A metadata", "categorical",
     "first tag (normalized) that is not \"Remote\", does not contain \"degree\" and is not a "
     "level word (src.leakage.is_level_tag); \"none\" if there is none"),
    ("n_tags", "A metadata", "numeric", "number of tags, not counting level-word tags"),
    ("post_dow", "A metadata", "categorical",
     "weekday (Mon..Sun) of created_at in Europe/Berlin time"),
    ("post_hour", "A metadata", "numeric", "hour 0-23 of created_at in Europe/Berlin time"),
    ("title_n_words", "B title", "numeric", "number of whitespace-separated words in the title"),
    ("title_junior", "B title", "binary",
     "1 if the title contains junior | jr. | einsteiger | entry | graduate | absolvent | trainee"),
    ("title_senior", "B title", "binary",
     "1 if the title contains senior | sr. | lead | head | leiter | leitung | principal | "
     "director | chief | vice president | vp (whole word)"),
    ("title_manager", "B title", "binary", "1 if the title contains manager | managerin"),
    ("title_assistant", "B title", "binary",
     "1 if the title contains assistant | assistenz | helfer | aushilfe"),
    ("title_student_word", "B title", "binary",
     "1 if the title contains werkstudent | praktik | intern (whole word) | ausbildung | azubi "
     "| student"),
    ("title_gender_marker", "B title", "binary",
     "1 if the title has a German-style gender marker such as (m/w/d), (w/m/d), (m/f/d), "
     "(f/m/x), (all genders)"),
    ("desc_n_chars", "C description", "numeric",
     "characters in the cleaned description (the notebook applies log1p)"),
    ("desc_n_bullets", "C description", "numeric", "number of <li> elements in the description"),
    ("desc_lang_de", "C description", "binary",
     "1 if the description is German by stopword counts (src.text_utils.detect_language)"),
    ("years_mentioned", "C description", "binary",
     "1 if the description states a required number of years of experience"),
    ("years_min", "C description", "numeric",
     "smallest required number of years of experience found (1-15); NaN if none"),
    ("n_entry_cues", "C description", "numeric",
     "number of distinct ENTRY_CUES phrases in the description (src/config.py)"),
    ("n_senior_cues", "C description", "numeric",
     "number of distinct SENIOR_CUES phrases in the description (src/config.py)"),
    ("n_degree_cues", "C description", "numeric",
     "number of distinct DEGREE_CUES phrases in the description (src/config.py)"),
]
SOURCE_SPEC = ("source", "A metadata", "categorical",
               "data source; a feature only when the data contain more than one source")

# Columns that must never be features (the target, its source, and
# collection bookkeeping).
FORBIDDEN = {"job_types", "level_raw", "label", "y", "url", "slug", "first_seen_snapshot",
             "n_snapshots_seen", "collected_at_utc", "collected_at", "id"}

DOW = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
# "" plus the non-place markers in config (full match, case-insensitive)
_UNSPECIFIED_CITY = {""} | {normalize(v) for v in config.NON_PLACE_CITY_VALUES}
_UNSPECIFIED_PATTERNS = [re.compile(p, re.IGNORECASE) for p in config.NON_PLACE_CITY_PATTERNS]

# Title keywords: case-insensitive substrings, so German compounds count
# ("Projektleiter", "Werkstudentin", "Lagerhelfer"); "intern" and "vp" are whole
# words; "jr." / "sr." must start a word.
def _rx(substrings=(), whole_words=(), word_start=()):
    parts = [re.escape(s) for s in substrings]
    parts += [rf"(?<!\w){re.escape(w)}(?!\w)" for w in whole_words]
    parts += [rf"(?<!\w){re.escape(w)}" for w in word_start]
    return re.compile("|".join(parts), re.IGNORECASE)


TITLE_FLAGS = {
    "title_junior": _rx(["junior", "einsteiger", "entry", "graduate", "absolvent", "trainee"],
                        word_start=["jr."]),
    "title_senior": _rx(["senior", "lead", "head", "leiter", "leitung", "principal", "director",
                         "chief", "vice president"], whole_words=["vp"], word_start=["sr."]),
    "title_manager": _rx(["manager"]),  # also covers "managerin"
    "title_assistant": _rx(["assistant", "assistenz", "helfer", "aushilfe"]),
    "title_student_word": _rx(["werkstudent", "praktik", "ausbildung", "azubi", "student"],
                              whole_words=["intern"]),
}
# Gender markers: 2-4 single letters joined by "/" or "|" ("m/w/d", "(H/F)",
# "m|w|d"), or a parenthesised word marker ("(all genders)", "(gn)").
GENDER_MARKER = re.compile(
    r"(?<!\w)[mwfdxh]\s*[/|]\s*[mwfdxh](?:\s*[/|]\s*[mwfdxh]){0,2}(?!\w)"
    r"|\(\s*(?:all\s+genders?|alle\s+geschlechter|all\s+identities|gn\*?)\s*\)",
    re.IGNORECASE)


def feature_specs(include_source: bool = False) -> list[tuple]:
    specs = list(FEATURE_SPECS)
    if include_source:
        n_meta = sum(s[1] == "A metadata" for s in FEATURE_SPECS)
        specs.insert(n_meta, SOURCE_SPEC)  # after the other metadata columns
    return specs


def feature_names(include_source: bool = False) -> list[str]:
    return [s[0] for s in feature_specs(include_source)]


def assert_allowed_features(columns) -> None:
    bad = set(columns) & FORBIDDEN
    assert not bad, f"forbidden columns used as features: {sorted(bad)}"
    assert not [c for c in columns if "level" in c.lower()], "level_* columns are never features"


# Case-insensitive alias map: the variants in config.CITY_ALIASES plus the German
# names themselves ("MÜNCHEN" -> "München").
_CITY_ALIASES = {normalize(k): v for k, v in config.CITY_ALIASES.items()}
_CITY_ALIASES.update({normalize(v): v for v in config.CITY_ALIASES.values()})


def raw_city(location) -> str:
    """Location text before the first comma, stripped (no alias mapping)."""
    text = "" if location is None or (isinstance(location, float) and np.isnan(location)) \
        else str(location)
    return text.split(",")[0].strip()


def is_non_place(city: str) -> bool:
    """True for empty values and for remote / hybrid / nationwide markers."""
    key = normalize(city)
    return key in _UNSPECIFIED_CITY or any(rx.fullmatch(key) for rx in _UNSPECIFIED_PATTERNS)


def city_from_location(location) -> str:
    city = raw_city(location)
    if is_non_place(city):
        return "unspecified"
    return _CITY_ALIASES.get(normalize(city), city)


def _primary_tag(tags) -> str:
    for t in tags or []:
        key = normalize(t)
        if key and key != "remote" and "degree" not in key and not is_level_tag(key):
            return key
    return "none"


def _flag(rx: re.Pattern, text: str) -> int:
    return int(bool(rx.search(text)))


def build_features(df: pd.DataFrame, include_source: bool | None = None) -> pd.DataFrame:
    """Feature table indexed by id (columns in the order of feature_names())."""
    if include_source is None:
        include_source = df["source"].nunique() > 1
    titles = df["title"].fillna("").astype(str)
    if "description_text" in df.columns:
        texts = df["description_text"].fillna("").astype(str)
    else:
        texts = df["description_html"].map(html_to_text)
    tags = df["tags"].map(lambda t: list(t) if isinstance(t, (list, tuple)) else [])
    local = pd.to_datetime(df["created_at"].astype("int64"), unit="s", utc=True) \
        .dt.tz_convert(config.LOCAL_TZ)
    years = texts.map(extract_years_experience)

    out = pd.DataFrame(index=pd.Index(df["id"], name="id"))
    v = lambda s: s.to_numpy()  # noqa: E731  (align by position, not by index)
    out["remote"] = v(df["remote"].astype(bool).astype(int))
    out["city"] = v(df["location"].map(city_from_location))
    out["company"] = v(df["company_name"].fillna("").astype(str).str.strip())
    out["primary_tag"] = v(tags.map(_primary_tag))
    out["n_tags"] = v(tags.map(lambda ts: sum(not is_level_tag(t) for t in ts)))
    out["post_dow"] = v(local.dt.dayofweek.map(lambda d: DOW[d]))
    out["post_hour"] = v(local.dt.hour.astype(int))
    if include_source:
        out["source"] = v(df["source"].astype(str))
    out["title_n_words"] = v(titles.map(lambda t: len(t.split())))
    for name, rx in TITLE_FLAGS.items():
        out[name] = v(titles.map(lambda t, rx=rx: _flag(rx, t)))
    out["title_gender_marker"] = v(titles.map(lambda t: _flag(GENDER_MARKER, t)))
    out["desc_n_chars"] = v(texts.str.len())
    if "description_html" in df.columns:
        out["desc_n_bullets"] = v(df["description_html"].map(count_list_items))
    else:
        out["desc_n_bullets"] = 0
    out["desc_lang_de"] = v(texts.map(lambda t: int(detect_language(t) == "de")))
    out["years_mentioned"] = v(years.map(lambda ys: int(bool(ys))))
    out["years_min"] = v(years.map(lambda ys: float(min(ys)) if ys else np.nan))
    out["n_entry_cues"] = v(texts.map(lambda t: count_cues(t, config.ENTRY_CUES)))
    out["n_senior_cues"] = v(texts.map(lambda t: count_cues(t, config.SENIOR_CUES)))
    out["n_degree_cues"] = v(texts.map(lambda t: count_cues(t, config.DEGREE_CUES)))

    expected = feature_names(include_source)
    assert list(out.columns) == expected, (list(out.columns), expected)
    assert_allowed_features(out.columns)
    return out


def write_feature_columns(path: Path, include_source: bool = False) -> list[dict]:
    rows = [{"name": n, "group": g, "type": t, "definition": d}
            for n, g, t, d in feature_specs(include_source)]
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(rows, indent=2, ensure_ascii=False), encoding="utf-8")
    return rows


def read_feature_columns(path: Path) -> list[dict]:
    return json.loads(Path(path).read_text(encoding="utf-8"))
