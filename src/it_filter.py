"""Non-IT scope filter. Uses ONLY the title and the tags.

It never looks at job_types or the label. FROZEN after review round 2
(2026-10-10): later steps must not change this file or its word lists.

Title logic, in this order:
1. Remove every exception phrase (with the rest of its word) from the title.
2. If a SALES exception was present: IT only if the rest has a ROLE term.
   Tags are ignored.
3. Else, if a DEVELOPMENT exception was present: IT if the rest has a ROLE or
   DOMAIN term. Tags are ignored.
4. Else: IT if the title has a ROLE or DOMAIN term, or the posting has an IT tag.

Run:  python -m src.it_filter   (writes reports/it_filter_audit.md)
"""

import re
from collections import Counter
from typing import NamedTuple

import pandas as pd

from src import config
from src.text_utils import normalize, phrase_pattern

IT_TAGS = {normalize(t) for t in config.IT_TAGS_SEED + config.IT_TAGS_ADDED}


def _alternation(patterns: list[str], flags=re.IGNORECASE) -> re.Pattern:
    return re.compile("|".join(f"(?:{p})" for p in patterns), flags)


# "entwickler" (Fix B): standalone, or after an IT prefix (glued, hyphen or space).
_ENTWICKLER = (r"(?<!\w)(?:(?:"
               + "|".join(phrase_pattern(p, left=False) for p in config.ENTWICKLER_IT_PREFIXES)
               + r")[\s\-]*)?entwickler")
_ROLE_RX = _alternation(
    [phrase_pattern(t) for t in config.TITLE_ROLE_TERMS]
    + [phrase_pattern(t, right=True) for t in config.TITLE_ROLE_WHOLE_WORDS]
    + [_ENTWICKLER]
)
# AI rule (Fix C): an AI word (whole word or hyphen-joined prefix) AND a role
# word anywhere, also inside compounds.
_AI_WORD_RX = _alternation([phrase_pattern(w, right=True) for w in config.AI_WORDS])
_AI_ROLE_RX = _alternation([re.escape(w) for w in config.AI_ROLE_WORDS])
_DOMAIN_RX = _alternation(
    [phrase_pattern(t) for t in config.TITLE_DOMAIN_TERMS]
    + [phrase_pattern(t, right=True) for t in config.TITLE_DOMAIN_WHOLE_WORDS]
    + [phrase_pattern(t, left=False) for t in config.TITLE_DOMAIN_INFIX]
)
# Case-sensitive "IT" (DOMAIN): not glued to other letters on either side, so
# "IT-Administrator" and "IT Support" match, "it", "ITALY" and "Edit" do not.
_LETTER = r"[^\W\d_]"
_IT_TOKEN_RX = re.compile(rf"(?<!{_LETTER}){re.escape(config.TITLE_IT_UPPER_TOKEN)}(?!{_LETTER})")
# Exceptions: stems remove the rest of their word ("Vertriebsmitarbeiter",
# "Business Developer:in"); "sales" is a whole word (not "Salesforce").
_SALES_RX = _alternation(
    [phrase_pattern(t) + r"\w*" for t in config.SALES_EXCEPTION_STEMS]
    + [phrase_pattern(t, right=True) for t in config.SALES_EXCEPTION_WHOLE_WORDS]
)
_DEVELOPMENT_RX = _alternation([phrase_pattern(t) + r"\w*"
                                for t in config.DEVELOPMENT_EXCEPTION_STEMS])


class TitleResult(NamedTuple):
    is_it: bool
    exception: str        # "", "sales" or "development"
    removed: tuple        # exception phrases removed from the title
    hit: str              # "role:...", "ai-role:...", "domain:..." or ""

    @property
    def detail(self) -> str:
        if not self.exception:
            return self.hit
        return f"{self.hit or 'no IT term'} [{self.exception} exception: {', '.join(self.removed)}]"


def _clean(title) -> str:
    if title is None or (isinstance(title, float) and pd.isna(title)):
        return ""
    return re.sub(r"\s+", " ", str(title)).strip()


def _role_hit(text: str) -> str:
    m = _ROLE_RX.search(text)
    if m:
        return f"role:{m.group(0).strip()}"
    w = _AI_WORD_RX.search(text)
    r = _AI_ROLE_RX.search(text)
    if w and r:
        return f"ai-role:{w.group(0)} + {r.group(0)}"
    return ""


def _domain_hit(text: str) -> str:
    m = _DOMAIN_RX.search(text)
    if m:
        return f"domain:{m.group(0)}"
    if _IT_TOKEN_RX.search(text):
        return "domain:IT"
    return ""


def title_check(title) -> TitleResult:
    """Steps 1-4 of the title logic (step 4 without the tags)."""
    title = _clean(title)
    sales = [m.group(0) for m in _SALES_RX.finditer(title)]
    rest = _SALES_RX.sub(" ", title) if sales else title
    dev = [m.group(0) for m in _DEVELOPMENT_RX.finditer(rest)]
    rest = _DEVELOPMENT_RX.sub(" ", rest) if dev else rest
    role = _role_hit(rest)
    if sales:
        return TitleResult(bool(role), "sales", tuple(sales + dev), role)
    domain = "" if role else _domain_hit(rest)
    hit = role or domain
    return TitleResult(bool(hit), "development" if dev else "", tuple(dev), hit)


def tag_check(tags) -> tuple[bool, str]:
    hits = sorted({normalize(t) for t in (tags or [])} & IT_TAGS)
    return bool(hits), ", ".join(hits)


def is_it(title, tags) -> tuple[bool, str]:
    """(is IT, reason) with reason in "tag", "title", "both", "non-IT".

    With a SALES or DEVELOPMENT exception in the title, the tags are ignored.
    """
    tr = title_check(title)
    if tr.exception:
        return tr.is_it, "title" if tr.is_it else "non-IT"
    by_tag, _ = tag_check(tags)
    if by_tag and tr.is_it:
        return True, "both"
    if by_tag:
        return True, "tag"
    if tr.is_it:
        return True, "title"
    return False, "non-IT"


def apply_filter(df: pd.DataFrame) -> pd.DataFrame:
    """Add is_it, it_reason, it_tag_hits, it_title_detail, it_exception (copy)."""
    out = df.copy()
    tag_res = [tag_check(t) for t in out["tags"]]
    title_res = [title_check(t) for t in out["title"]]
    res = [is_it(ti, ta) for ti, ta in zip(out["title"], out["tags"])]
    out["is_it"] = pd.Series([r[0] for r in res], index=out.index, dtype=bool)
    for col, values in [("it_reason", [r[1] for r in res]),
                        ("it_tag_hits", [r[1] for r in tag_res]),
                        ("it_title_detail", [r.detail for r in title_res]),
                        ("it_exception", [r.exception for r in title_res])]:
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


def _term_list(terms) -> str:
    brief = set(config.TITLE_TERMS_FROM_BRIEF)
    return ", ".join(t if t in brief else f"{t}*" for t in terms)


def audit_markdown(filtered: pd.DataFrame) -> str:
    n = len(filtered)
    reasons = filtered["it_reason"].value_counts().reindex(
        ["tag", "title", "both", "non-IT"], fill_value=0)
    non_it = filtered[~filtered["is_it"]]
    it = filtered[filtered["is_it"]]
    exc = filtered[filtered["it_exception"] != ""]
    exc_non_it = exc[~exc["is_it"]]
    exc_it = exc[exc["is_it"]]
    tags_overruled = exc_non_it[exc_non_it["tags"].map(lambda t: tag_check(t)[0])]

    tag_counts: Counter = Counter()
    for tags in non_it["tags"]:
        tag_counts.update({normalize(t) for t in tags})
    top_tags = pd.DataFrame(tag_counts.most_common(40), columns=["tag", "n_postings"])

    def sample_titles(part: pd.DataFrame, cols) -> pd.DataFrame:
        if part.empty:
            return part[cols]
        return part.sample(n=min(40, len(part)), random_state=config.RANDOM_STATE)[cols]

    exc_counts = exc.groupby(["it_exception", "is_it"]).size()
    parts = [
        "# IT filter audit\n",
        "Generated by `python -m src.it_filter` from data/interim/arbeitnow_flat.csv "
        "(all unique postings, every label). The filter uses only title and tags. "
        "Frozen after review round 2 (2026-10-10).\n",
        f"## Counts by reason (n = {n})\n",
        _md_table(pd.DataFrame({"reason": reasons.index, "n_postings": reasons.values})),
        "Titles with an exception phrase (tags ignored): " + ", ".join(
            f"{e} exception -> {'IT' if i else 'non-IT'}: {c}"
            for (e, i), c in exc_counts.items())
        + f". Non-IT exception titles whose IT tags were overruled: {len(tags_overruled)}.\n",
        "## Title rule\n",
        "1. Remove every exception phrase (with the rest of its word) from the title.\n"
        "2. SALES exception present: IT only if the rest has a ROLE term (tags ignored).\n"
        "3. Else DEVELOPMENT exception present: IT if the rest has a ROLE or DOMAIN term "
        "(tags ignored).\n"
        "4. Else: IT if the title has a ROLE or DOMAIN term, or the posting has an IT tag.\n",
        "Terms marked * were added beyond the project brief.\n",
        f"- **ROLE terms** ({len(config.TITLE_ROLE_TERMS)}): "
        f"{_term_list(config.TITLE_ROLE_TERMS)}",
        f"- ROLE whole words: {_term_list(config.TITLE_ROLE_WHOLE_WORDS)}",
        "- ROLE \"entwickler\": standalone, or after one of the prefixes "
        f"{', '.join(config.ENTWICKLER_IT_PREFIXES)}*",
        f"- ROLE AI rule*: one of {', '.join(config.AI_WORDS)} (whole word or hyphen-joined "
        f"prefix) AND one of {', '.join(config.AI_ROLE_WORDS)} (anywhere, also in compounds)",
        f"- **DOMAIN terms** ({len(config.TITLE_DOMAIN_TERMS)}): "
        f"{_term_list(config.TITLE_DOMAIN_TERMS)}",
        f"- DOMAIN whole words: {_term_list(config.TITLE_DOMAIN_WHOLE_WORDS)}",
        f"- DOMAIN inside compounds: {_term_list(config.TITLE_DOMAIN_INFIX)}",
        "- DOMAIN token: \"IT\" (case-sensitive, not touching other letters: "
        "\"IT-Administrator\", \"IT Support\")",
        f"- **SALES exceptions**: stems {', '.join(config.SALES_EXCEPTION_STEMS)}; whole words "
        f"{', '.join(config.SALES_EXCEPTION_WHOLE_WORDS)} (\"sales\" does not match "
        "\"Salesforce\")",
        f"- **DEVELOPMENT exceptions**: stems {', '.join(config.DEVELOPMENT_EXCEPTION_STEMS)}",
        "",
        "Matching: case-insensitive unless stated; a term starts at a word boundary and may "
        "continue (\"software\" matches \"Softwareentwicklung\"); a space or hyphen inside a "
        "term matches spaces, hyphens or nothing (\"full stack\" = \"Full-Stack\" = "
        "\"Fullstack\").\n",
        "## Tag rule\n",
        "Exact match of the normalized tag; \"engineering\" alone is not IT; the bare tag "
        "\"it\" is not an IT tag (removed in review round 1).\n",
        f"- IT tags from the brief: {', '.join(config.IT_TAGS_SEED)}",
        f"- IT tags added: {', '.join(config.IT_TAGS_ADDED)}\n",
        "## 40 most frequent tags among NON-IT postings\n",
        _md_table(top_tags),
        "## 40 random NON-IT titles (random_state=42)\n",
        _md_table(sample_titles(non_it, ["title", "it_title_detail"])),
        "## 40 random IT titles (random_state=42)\n",
        _md_table(sample_titles(it, ["title", "it_reason", "it_tag_hits", "it_title_detail"])),
        "## Exception titles that are NON-IT (up to 40, random_state=42)\n",
        _md_table(sample_titles(exc_non_it, ["title", "it_title_detail", "it_tag_hits"])),
        "## Exception titles that are IT (up to 40, random_state=42)\n",
        _md_table(sample_titles(exc_it, ["title", "it_title_detail"])),
    ]
    return "\n".join(parts)


def write_audit(flat: pd.DataFrame) -> pd.DataFrame:
    from src.review_reports import changes_sections

    filtered = apply_filter(flat)
    text = audit_markdown(filtered) + changes_sections(filtered)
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
