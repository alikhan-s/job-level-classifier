"""Non-IT scope filter. Uses ONLY the title and the tags.

It never looks at job_types or the label.

Run:  python -m src.it_filter   (writes reports/it_filter_audit.md)
"""

import re
from collections import Counter

import pandas as pd

from src import config
from src.text_utils import normalize, phrase_pattern

IT_TAGS = {normalize(t) for t in config.IT_TAGS_SEED + config.IT_TAGS_ADDED}


def _alternation(patterns: list[str]) -> re.Pattern | None:
    return re.compile("|".join(f"(?:{p})" for p in patterns), re.IGNORECASE) if patterns else None


_TITLE_IT_RX = _alternation(
    [phrase_pattern(t) for t in config.TITLE_IT_TERMS_SEED + config.TITLE_IT_TERMS_ADDED]
    + [phrase_pattern(t, right=True)
       for t in config.TITLE_IT_WHOLE_WORDS_SEED + config.TITLE_IT_WHOLE_WORDS_ADDED]
    + [phrase_pattern(t, left=False) for t in config.TITLE_IT_INFIX_SEED]
)
# Case-sensitive "IT": not glued to other letters on either side, so
# "IT-Administrator" and "IT Support" match, "it", "ITALY" and "Edit" do not.
_LETTER = r"[^\W\d_]"
_IT_TOKEN_RX = re.compile(rf"(?<!{_LETTER}){re.escape(config.TITLE_IT_UPPER_TOKEN)}(?!{_LETTER})")
# Exception phrases. A stem also removes the rest of its word
# ("Vertriebsmitarbeiter", "Business Developer"), so the remaining text keeps
# only the other words of the title.
_EXCEPTION_RX = _alternation(
    [phrase_pattern(t) + r"\w*" for t in config.TITLE_NON_IT_EXCEPTION_STEMS_SEED
     + config.TITLE_NON_IT_EXCEPTIONS_ADDED]
    + [phrase_pattern(t, right=True) for t in config.TITLE_NON_IT_EXCEPTION_WHOLE_WORDS_SEED]
)

VETO_PREFIX = "exception:"


def title_check(title) -> tuple[bool, str]:
    """(is IT by title, detail).

    (a) exception phrases (sales, vertrieb, business development, ...) are
    removed from the title; (b) IT terms are searched in the remaining text;
    (c) if an exception phrase was present and the remaining text has no IT
    term, detail starts with "exception:" and is_it() treats the posting as
    NON-IT regardless of its tags.
    """
    title = "" if title is None or (isinstance(title, float) and pd.isna(title)) else str(title)
    title = re.sub(r"\s+", " ", title).strip()
    removed = [m.group(0) for m in _EXCEPTION_RX.finditer(title)] if _EXCEPTION_RX else []
    rest = _EXCEPTION_RX.sub(" ", title) if removed else title
    note = f" (after removing {', '.join(removed)})" if removed else ""
    m = _TITLE_IT_RX.search(rest)
    if m:
        return True, f"term:{m.group(0)}{note}"
    if _IT_TOKEN_RX.search(rest):
        return True, f"token:IT{note}"
    if removed:
        return False, VETO_PREFIX + ", ".join(removed)
    return False, ""


def tag_check(tags) -> tuple[bool, str]:
    hits = sorted({normalize(t) for t in (tags or [])} & IT_TAGS)
    return bool(hits), ", ".join(hits)


def is_it(title, tags) -> tuple[bool, str]:
    """(is IT, reason) with reason in "tag", "title", "both", "non-IT".

    A title with an exception phrase and no IT term in the rest is NON-IT
    even when its tags are IT tags.
    """
    by_title, detail = title_check(title)
    if detail.startswith(VETO_PREFIX):
        return False, "non-IT"
    by_tag, _ = tag_check(tags)
    if by_tag and by_title:
        return True, "both"
    if by_tag:
        return True, "tag"
    if by_title:
        return True, "title"
    return False, "non-IT"


def apply_filter(df: pd.DataFrame) -> pd.DataFrame:
    """Add is_it, it_reason, it_tag_hits, it_title_detail columns (copy)."""
    out = df.copy()
    tag_res = [tag_check(t) for t in out["tags"]]
    title_res = [title_check(t) for t in out["title"]]
    res = [is_it(ti, ta) for ti, ta in zip(out["title"], out["tags"])]
    out["is_it"] = pd.Series([r[0] for r in res], index=out.index, dtype=bool)
    for col, values in [("it_reason", [r[1] for r in res]),
                        ("it_tag_hits", [r[1] for r in tag_res]),
                        ("it_title_detail", [r[1] for r in title_res])]:
        out[col] = pd.Series(values, index=out.index, dtype=object)
    return out


def _md_table(df: pd.DataFrame) -> str:
    if df.empty:
        return "_(none)_\n"
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for row in df.itertuples(index=False):
        lines.append("| " + " | ".join(str(v).replace("|", "\\|") for v in row) + " |")
    return "\n".join(lines) + "\n"


def audit_markdown(filtered: pd.DataFrame) -> str:
    n = len(filtered)
    reasons = filtered["it_reason"].value_counts().reindex(
        ["tag", "title", "both", "non-IT"], fill_value=0)
    non_it = filtered[~filtered["is_it"]]
    it = filtered[filtered["is_it"]]
    vetoed = filtered[filtered["it_title_detail"].str.startswith(VETO_PREFIX)]
    exc_but_it = filtered[filtered["it_title_detail"].str.contains("(after removing", regex=False)]
    veto_beats_tag = vetoed[vetoed["tags"].map(lambda t: tag_check(t)[0])]

    tag_counts: Counter = Counter()
    for tags in non_it["tags"]:
        tag_counts.update({normalize(t) for t in tags})
    top_tags = pd.DataFrame(tag_counts.most_common(40), columns=["tag", "n_postings"])

    def sample_titles(part: pd.DataFrame, cols) -> pd.DataFrame:
        if part.empty:
            return part[cols]
        return part.sample(n=min(40, len(part)), random_state=config.RANDOM_STATE)[cols]

    parts = [
        "# IT filter audit\n",
        "Generated by `python -m src.it_filter` from data/interim/arbeitnow_flat.csv "
        "(all unique postings, every label). The filter uses only title and tags.\n",
        f"## Counts by reason (n = {n})\n",
        _md_table(pd.DataFrame({"reason": reasons.index, "n_postings": reasons.values})),
        f"Titles with an exception word (business development, sales, vertrieb, ...) and no "
        f"IT term in the rest of the title: {len(vetoed)} postings, all NON-IT; "
        f"{len(veto_beats_tag)} of them have IT tags that are overruled. Titles with an "
        f"exception word AND an IT term in the rest: {len(exc_but_it)} postings (IT).\n",
        "## 40 most frequent tags among NON-IT postings\n",
        _md_table(top_tags),
        "## 40 random NON-IT titles (random_state=42)\n",
        _md_table(sample_titles(non_it, ["title", "it_title_detail"])),
        "## 40 random IT titles (random_state=42)\n",
        _md_table(sample_titles(it, ["title", "it_reason", "it_tag_hits", "it_title_detail"])),
        "## Titles kept NON-IT by an exception (up to 40, random_state=42)\n",
        _md_table(sample_titles(vetoed, ["title", "it_title_detail", "it_tag_hits"])),
        "## Exception word but IT term in the rest of the title (up to 40, random_state=42)\n",
        _md_table(sample_titles(exc_but_it, ["title", "it_title_detail"])),
        "## Words added beyond the seed lists\n",
        f"- IT tags added: {config.IT_TAGS_ADDED or 'none'}\n",
        f"- Title IT terms added: {config.TITLE_IT_TERMS_ADDED or 'none'}\n",
        f"- Title IT whole words added: {config.TITLE_IT_WHOLE_WORDS_ADDED or 'none'}\n",
        f"- Title exceptions added: {config.TITLE_NON_IT_EXCEPTIONS_ADDED or 'none'}\n",
        "\n## Matching notes\n",
        "- Tags: exact match of the normalized tag; \"engineering\" alone is not IT.\n",
        "- Title terms: case-insensitive, must start at a word boundary and may continue "
        "(\"software\" matches \"Softwareentwicklung\"); a space or hyphen inside a term "
        "matches spaces, hyphens or nothing (\"full stack\" = \"Full-Stack\" = \"Fullstack\").\n",
        f"- Whole-word only: {config.TITLE_IT_WHOLE_WORDS_SEED + config.TITLE_IT_WHOLE_WORDS_ADDED}. "
        "Matched inside German "
        f"compounds too: {config.TITLE_IT_INFIX_SEED} (\"Anwendungsentwickler\").\n",
        "- \"IT\" is case-sensitive and must not touch other letters "
        "(\"IT-Administrator\", \"IT Support\").\n",
        "- Exceptions: the stems "
        f"{config.TITLE_NON_IT_EXCEPTION_STEMS_SEED} (with the rest of their word) and the "
        f"whole words {config.TITLE_NON_IT_EXCEPTION_WHOLE_WORDS_SEED} are removed from the "
        "title (\"sales\" does not match \"Salesforce\"). IT terms are searched in the remaining "
        "text. If an exception was removed and the rest has no IT term, the posting is NON-IT "
        "regardless of its tags.\n",
    ]
    return "\n".join(parts)


def write_audit(flat: pd.DataFrame) -> pd.DataFrame:
    from src.review_reports import changes_markdown, read_baseline

    filtered = apply_filter(flat)
    text = audit_markdown(filtered)
    base = read_baseline()
    if base is not None:
        text += "\n" + changes_markdown(filtered, base)
    config.REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    config.IT_FILTER_AUDIT_MD.write_text(text, encoding="utf-8")
    return filtered


def main() -> None:
    from src.load_raw import read_flat

    filtered = write_audit(read_flat(config.FLAT_CSV))
    print(filtered["it_reason"].value_counts().to_string())
    print(f"Saved {config.IT_FILTER_AUDIT_MD.relative_to(config.PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
