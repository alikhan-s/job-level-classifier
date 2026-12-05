"""Leakage checks on the FINAL main rows (reports/leakage_checks.md).

Check 1: tags that are level words. A tag is a level word if src/labels.py maps
its normalized form to ENTRY / EXPERIENCED / STUDENT by exact table lookup, or
it is in config.LEVEL_TAG_EXTRA_WORDS. These tags are ignored when tag features
are built (use is_level_tag()).

Checks 2 and 3: level strings from job_types echoed in the descriptions, and
structured level lines ("Karrierestufe: ...") in the descriptions.

Run:  python -m src.leakage
"""

import json
import re
import sys
from collections import Counter

import pandas as pd

from src import config
from src.it_filter import _md_table
from src.labels import ENTRY, EXACT, EXPERIENCED, STUDENT, categorize
from src.text_utils import html_to_text, normalize

LEVEL_CATEGORIES = (ENTRY, EXPERIENCED, STUDENT)
_EXTRA = {normalize(w) for w in config.LEVEL_TAG_EXTRA_WORDS}

# Check 2: ENTRY / EXPERIENCED strings from job_types (normalized).
ECHO_STRINGS = ["berufseinstieg", "berufserfahren", "entry", "experienced",
                "professional / experienced", "teamleitung", "mid", "mid-senior", "traineeship",
                "trainee-programm", "geschäftsleitung", "manager", "executive"]
STRUCTURED_LEVEL_RX = re.compile(
    r"(karrierestufe|erfahrungsstufe|erfahrungslevel|berufslevel|experience level|career level"
    r"|seniority level|seniority|job level)\s*[:：]", re.IGNORECASE)
STOP_SHARE = 0.01


def is_level_tag(tag) -> bool:
    key = normalize(tag)
    return key in _EXTRA or (key in EXACT and EXACT[key][0] in LEVEL_CATEGORIES)


def _whole_phrase(s: str) -> re.Pattern:
    body = r"\s+".join(re.escape(p) for p in s.split())
    return re.compile(rf"(?<!\w){body}(?!\w)", re.IGNORECASE)


def check_level_tags(main: pd.DataFrame) -> dict:
    per_tag: dict[str, Counter] = {}
    keyword_only: dict[str, Counter] = {}
    has_level_tag = []
    for tags, label in zip(main["tags"], main["label"]):
        found = False
        for key in {normalize(t) for t in tags}:
            if is_level_tag(key):
                per_tag.setdefault(key, Counter())[label] += 1
                found = True
            elif categorize(key) in LEVEL_CATEGORIES:
                keyword_only.setdefault(key, Counter())[label] += 1
        has_level_tag.append(found)
    return {"per_tag": per_tag, "keyword_only": keyword_only,
            "has_level_tag": pd.Series(has_level_tag, index=main.index)}


def check_description_echo(main: pd.DataFrame, texts: pd.Series) -> pd.DataFrame:
    norm_types = main["job_types"].map(lambda vals: {normalize(x) for x in vals})
    rows = []
    for s in ECHO_STRINGS:
        rx = _whole_phrase(s)
        carries = norm_types.map(lambda t, s=s: s in t)
        contains = texts.map(lambda t, rx=rx: bool(rx.search(t)))
        n_c, n_n = int(carries.sum()), int((~carries).sum())
        rows.append({
            "job_types string": s,
            "rows carrying it": n_c,
            "share of those with it in description": (
                f"{contains[carries].mean():.1%}" if n_c else "-"),
            "rows not carrying it": n_n,
            "share of those with it in description ": (
                f"{contains[~carries].mean():.1%}" if n_n else "-"),
        })
    return pd.DataFrame(rows)


def structured_level_lines(texts: pd.Series) -> tuple[pd.Series, list[str]]:
    matches = texts.map(lambda t: STRUCTURED_LEVEL_RX.search(t))
    has = matches.map(bool)
    snippets = []
    sample = matches[has]
    if len(sample):
        sample = sample.sample(n=min(10, len(sample)), random_state=config.RANDOM_STATE)
    for idx, m in sample.items():
        t = texts[idx]
        a, b = max(0, m.start() - 30), min(len(t), m.end() + 30)
        snippets.append(t[a:b])
    return has, snippets


def leakage_report(main: pd.DataFrame, flat: pd.DataFrame) -> tuple[str, dict]:
    if "job_types" not in main.columns:  # jobs_main.csv does not store job_types
        main = main.merge(flat[["id", "job_types"]], on="id", how="left")
    if "description_text" in main.columns:
        texts = main["description_text"].fillna("").astype(str)
    else:
        texts = main["description_html"].map(html_to_text)
    n = len(main)
    by_class = main["label"].value_counts()

    d = check_level_tags(main)
    tag_rows = [{"tag": k, "main rows": sum(c.values()), "entry": c["entry"],
                 "experienced": c["experienced"]}
                for k, c in sorted(d["per_tag"].items(),
                                   key=lambda kv: (-sum(kv[1].values()), kv[0]))]
    kw_rows = [{"tag": k, "category (keyword)": categorize(k), "main rows": sum(c.values()),
                "entry": c["entry"], "experienced": c["experienced"]}
               for k, c in sorted(d["keyword_only"].items(),
                                  key=lambda kv: (-sum(kv[1].values()), kv[0]))]
    hl = d["has_level_tag"]
    n_tag_rows = int(hl.sum())
    tag_by_class = main.loc[hl, "label"].value_counts()

    echo = check_description_echo(main, texts)
    has_struct, snippets = structured_level_lines(texts)
    n_struct = int(has_struct.sum())
    pe_rx = _whole_phrase("professional / experienced")
    n_pe_ci = int(texts.map(lambda t: bool(pe_rx.search(t))).sum())
    n_pe_exact = int(texts.map(lambda t: "professional / experienced" in t).sum())
    stop = n_struct / n >= STOP_SHARE or n_pe_ci > 0

    def share(k, of):
        return f"{k / of:.1%}" if of else "-"

    lines = [
        "# Leakage checks\n",
        f"Over the FINAL main rows: {n} (entry {by_class.get('entry', 0)}, experienced "
        f"{by_class.get('experienced', 0)}). Descriptions are cleaned with "
        "src.text_utils.html_to_text.\n",
        "## Check 1: tags that are level words\n",
        "A tag is a level word if src/labels.py maps its normalized form to ENTRY, EXPERIENCED "
        "or STUDENT by exact table lookup, or it is one of "
        f"{', '.join(config.LEVEL_TAG_EXTRA_WORDS)} (config.LEVEL_TAG_EXTRA_WORDS). These tags "
        "are ignored when tag features are built (src.leakage.is_level_tag).\n",
        f"- Main rows with at least one level-word tag: {n_tag_rows} ({share(n_tag_rows, n)}): "
        f"entry {tag_by_class.get('entry', 0)} "
        f"({share(tag_by_class.get('entry', 0), by_class.get('entry', 0))} of entry rows), "
        f"experienced {tag_by_class.get('experienced', 0)} "
        f"({share(tag_by_class.get('experienced', 0), by_class.get('experienced', 0))} of "
        "experienced rows)\n",
        _md_table(pd.DataFrame(tag_rows, columns=["tag", "main rows", "entry", "experienced"])),
        "Not counted as level words: tags that src/labels.py reaches only through its keyword "
        "fallback (a level word inside a longer tag, e.g. \"marketing manager\"). Listed for "
        "information:\n",
        _md_table(pd.DataFrame(kw_rows, columns=["tag", "category (keyword)", "main rows",
                                                 "entry", "experienced"])),
        "## Check 2: job_types level strings echoed in the description\n",
        "Whole word / phrase, case-insensitive, in the cleaned description. Left: main rows "
        "whose job_types carry the string; right: main rows that do not.\n",
        _md_table(echo),
        "## Check 3: structured level lines in the description\n",
        f"Pattern: `{STRUCTURED_LEVEL_RX.pattern}` (case-insensitive).\n",
        f"- Main rows with a structured level line: {n_struct} ({share(n_struct, n)}); "
        f"stop threshold {STOP_SHARE:.0%}.",
        f"- Descriptions containing \"professional / experienced\" (case-insensitive): "
        f"{n_pe_ci}; exact case: {n_pe_exact}.\n",
        "Example snippets (up to 10, random_state=42, 30 characters on each side of the "
        "match):\n",
    ] + [f"- `{s}`" for s in snippets] + [
        "",
        "## Decision\n",
        ("**STOP**: a stop condition is met; decide how to handle it before modelling." if stop else
         "No stop condition met (structured level lines below 1% of main rows, and "
         "\"professional / experienced\" does not appear in any description)."),
    ]
    numbers = {"n": n, "n_tag_rows": n_tag_rows, "tag_by_class": tag_by_class.to_dict(),
               "per_tag": {r["tag"]: r["main rows"] for r in tag_rows},
               "n_struct": n_struct, "n_pe": n_pe_ci, "stop": stop, "echo": echo}
    return "\n".join(lines) + "\n", numbers


def write_leakage_report(main: pd.DataFrame, flat: pd.DataFrame) -> dict:
    text, numbers = leakage_report(main, flat)
    config.LEAKAGE_CHECKS_MD.write_text(text, encoding="utf-8")
    return numbers


def main() -> int:
    from src.load_raw import read_flat

    main_rows = pd.read_csv(config.MAIN_CSV, encoding="utf-8")
    main_rows["tags"] = main_rows["tags"].map(json.loads)
    numbers = write_leakage_report(main_rows, read_flat(config.FLAT_CSV))
    print(f"Wrote {config.LEAKAGE_CHECKS_MD.relative_to(config.PROJECT_ROOT)}; "
          f"stop = {numbers['stop']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
