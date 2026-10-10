"""Target mapping: job_types -> posting label.

Each job_types string gets ONE category (ENTRY, EXPERIENCED, STUDENT, OTHER):
(1) exact lookup of the normalized string in the tables of src/config.py,
(2) keyword fallback: word-boundary regexes built from the same words,
    checked in the order STUDENT, ENTRY, EXPERIENCED, OTHER,
(3) else OTHER.

Run:  python -m src.labels   (writes reports/job_types_mapping.csv)
"""

import re
from collections import Counter

import pandas as pd

from src import config
from src.text_utils import normalize, phrase_pattern

ENTRY, EXPERIENCED, STUDENT, OTHER = "ENTRY", "EXPERIENCED", "STUDENT", "OTHER"
CATEGORY_ORDER = [STUDENT, ENTRY, EXPERIENCED, OTHER]  # keyword priority

TABLES = {
    ENTRY: (config.ENTRY_SEED, config.ENTRY_ADDED),
    EXPERIENCED: (config.EXPERIENCED_SEED, config.EXPERIENCED_ADDED),
    STUDENT: (config.STUDENT_SEED, config.STUDENT_ADDED),
    OTHER: (config.OTHER_SEED, config.OTHER_ADDED),
}

EXACT: dict[str, tuple[str, str]] = {}  # normalized word -> (category, "seed"/"added")
for _cat in CATEGORY_ORDER:
    _seed, _added = TABLES[_cat]
    for _table_name, _words in (("seed", _seed), ("added", _added)):
        for _w in _words:
            _key = normalize(_w)
            if _key in EXACT and EXACT[_key][0] != _cat:
                raise ValueError(f"{_w!r} appears in two categories")
            EXACT.setdefault(_key, (_cat, _table_name))

# Longest words first so the reported matched keyword is the most specific one.
KEYWORDS = {
    cat: [(w, re.compile(phrase_pattern(w, left=True, right=True)))
          for w in sorted({normalize(x) for x in seed + added}, key=len, reverse=True)]
    for cat, (seed, added) in TABLES.items()
}


def classify_string(s: str) -> tuple[str, str, str]:
    """Return (category, rule, detail) for one job_types string.

    rule is "exact", "keyword" or "other"; detail is the table ("seed"/"added")
    for exact matches and the matched keyword for keyword matches.
    """
    key = normalize(s)
    if key in EXACT:
        cat, table = EXACT[key]
        return cat, "exact", table
    for cat in CATEGORY_ORDER:
        for word, rx in KEYWORDS[cat]:
            if rx.search(key):
                return cat, "keyword", word
    return OTHER, "other", ""


def categorize(s: str) -> str:
    return classify_string(s)[0]


def label_posting(job_types) -> str:
    """"student", "conflict", "entry", "experienced" or "none" (checked in this order)."""
    cats = {categorize(s) for s in (job_types or [])}
    if STUDENT in cats:
        return "student"
    if ENTRY in cats and EXPERIENCED in cats:
        return "conflict"
    if ENTRY in cats:
        return "entry"
    if EXPERIENCED in cats:
        return "experienced"
    return "none"


def mapping_table(job_types_lists) -> pd.DataFrame:
    """Every distinct normalized string with category, rule and posting count.

    Strings that fell through to OTHER (rule "other") with at least
    REVIEW_MIN_COUNT postings get needs_review=True and are put at the top:
    they might describe seniority and need a decision before the build continues.
    Keyword matches whose string also contains a keyword of another level
    category are flagged as well.
    """
    counts: Counter = Counter()
    for values in job_types_lists:
        counts.update({normalize(v) for v in values if normalize(v)})
    rows = []
    for key, n in counts.items():
        cat, rule, detail = classify_string(key)
        other_hits = sorted({c for c in (STUDENT, ENTRY, EXPERIENCED) if c != cat and any(
            rx.search(key) for _, rx in KEYWORDS[c])}) if rule == "keyword" else []
        review = ""
        if rule == "other" and n >= config.REVIEW_MIN_COUNT:
            review = f"fell through to OTHER with {n} postings: may describe seniority"
        elif other_hits:
            review = f"keyword match also hits {', '.join(other_hits)}"
        rows.append({
            "normalized": key, "category": cat, "rule": rule,
            "table": detail if rule == "exact" else "",
            "matched_keyword": detail if rule == "keyword" else "",
            "n_postings": n, "needs_review": bool(review), "review_note": review,
        })
    df = pd.DataFrame(rows, columns=["normalized", "category", "rule", "table",
                                     "matched_keyword", "n_postings", "needs_review",
                                     "review_note"])
    return df.sort_values(["needs_review", "n_postings", "normalized"],
                          ascending=[False, False, True], ignore_index=True)


def added_words() -> dict[str, list[str]]:
    return {cat: list(added) for cat, (_, added) in TABLES.items() if added}


def write_mapping_report(flat: pd.DataFrame) -> pd.DataFrame:
    table = mapping_table(flat["job_types"])
    config.REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    table.to_csv(config.JOB_TYPES_MAPPING_CSV, index=False, encoding="utf-8")
    return table


def print_mapping_summary(table: pd.DataFrame) -> None:
    print(f"Distinct job_types strings: {len(table)}")
    print(table.groupby(["category", "rule"]).size().to_string())
    adds = added_words()
    print("Words added beyond the seed tables:", adds if adds else "none")
    review = table[table["needs_review"]]
    if len(review):
        print(f"\n*** {len(review)} job_types string(s) need a decision before going further:")
        print(review[["normalized", "category", "rule", "n_postings", "review_note"]]
              .to_string(index=False))


def main() -> None:
    from src.load_raw import read_flat

    table = write_mapping_report(read_flat(config.FLAT_CSV))
    print_mapping_summary(table)


if __name__ == "__main__":
    main()
