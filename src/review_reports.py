"""Review reports for the non-IT filter and the target mapping.

Run:  python -m src.review_reports                    (writes the review reports)
      python -m src.review_reports --freeze-baseline  (once, before a filter change)

The baseline (reports/it_filter_before_review.csv) stores the IT-filter result
of every posting as it was when the user reviewed the audit (2026-10-10). It is
written once and never overwritten, so "Changes after review" and
reports/it_tag_only_review.md can always be regenerated against it.
The label column is only used for reporting; the filter never sees it.
"""

import argparse
import json
import re
import sys
from collections import Counter

import pandas as pd

from src import config
from src.it_filter import _md_table, apply_filter
from src.labels import ENTRY, EXPERIENCED, STUDENT, categorize, label_posting

BASELINE_COLUMNS = ["id", "title", "company_name", "tags", "label", "is_it", "it_reason",
                    "it_tag_hits", "it_title_detail"]

# CHECK 5 words: substring match (case-insensitive), plus whole words ki / ai.
REVIEW_SUBSTRINGS = ["data", "daten", "security", "sicherheit", "cyber", "system", "architect",
                     "digital", "tech", "analyst", "cloud", "crm", "erp", "informatik",
                     "automation"]
REVIEW_WHOLE_WORDS = ["ki", "ai"]


def labelled_filter(flat: pd.DataFrame) -> pd.DataFrame:
    out = apply_filter(flat)
    out["label"] = [label_posting(j) for j in out["job_types"]]
    return out


def freeze_baseline(flat: pd.DataFrame, path=None) -> None:
    path = config.IT_BASELINE_CSV if path is None else path
    if path.exists():
        raise FileExistsError(f"{path} already exists; the baseline is never overwritten")
    df = labelled_filter(flat)
    df = df.assign(tags=df["tags"].map(lambda v: json.dumps(v, ensure_ascii=False)))
    df[BASELINE_COLUMNS].to_csv(path, index=False, encoding="utf-8")
    print(f"Froze {len(df)} rows into {path.relative_to(config.PROJECT_ROOT)}")


def read_baseline(path=None) -> pd.DataFrame | None:
    path = config.IT_BASELINE_CSV if path is None else path
    if not path.exists():
        return None
    df = pd.read_csv(path, encoding="utf-8", keep_default_na=False)
    df["is_it"] = df["is_it"].astype(str) == "True"
    df["tags"] = df["tags"].map(json.loads)
    return df


def _tags_str(tags) -> str:
    return ", ".join(tags)


def _ranked(counter: Counter, n: int | None = None) -> list[tuple]:
    """Counter items by count (descending), ties alphabetical, so reports are
    identical between runs (set iteration order differs between processes)."""
    items = sorted(counter.items(), key=lambda kv: (-kv[1], str(kv[0])))
    return items if n is None else items[:n]


# ---------------------------------------------------------------------------
# Reports written by the build. The frozen modules (src/labels.py,
# src/it_filter.py) are only READ here: their own report writers resolve ties
# in set-iteration order, which differs between Python processes.
# ---------------------------------------------------------------------------
def deterministic_mapping_table(job_types_lists) -> pd.DataFrame:
    """labels.mapping_table with a deterministic matched_keyword: among the
    keywords of the assigned category that match, the longest one, ties
    alphabetical (labels.classify_string prefers the longest keyword too, but
    breaks ties in set order). Categories and rules are unchanged."""
    from src.labels import KEYWORDS, mapping_table

    table = mapping_table(job_types_lists)
    for i, row in table[table["rule"] == "keyword"].iterrows():
        hits = [w for w, rx in KEYWORDS[row["category"]] if rx.search(row["normalized"])]
        table.at[i, "matched_keyword"] = sorted(hits, key=lambda w: (-len(w), w))[0]
    return table


def write_mapping_report(flat: pd.DataFrame) -> pd.DataFrame:
    table = deterministic_mapping_table(flat["job_types"])
    config.REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    table.to_csv(config.JOB_TYPES_MAPPING_CSV, index=False, encoding="utf-8")
    return table


_TOP_TAGS_HEADING = "## 40 most frequent tags among NON-IT postings\n"
_NEXT_HEADING = "## 40 random NON-IT titles"


def write_audit(flat: pd.DataFrame) -> pd.DataFrame:
    """reports/it_filter_audit.md from it_filter.audit_markdown, with the top-tags
    table recomputed with alphabetical tie order, plus the change sections."""
    from src.it_filter import apply_filter, audit_markdown
    from src.text_utils import normalize

    filtered = apply_filter(flat)
    text = audit_markdown(filtered)
    counts: Counter = Counter()
    for tags in filtered.loc[~filtered["is_it"], "tags"]:
        counts.update({normalize(t) for t in tags})
    table = _md_table(pd.DataFrame(_ranked(counts, 40), columns=["tag", "n_postings"]))
    start = text.index(_TOP_TAGS_HEADING) + len(_TOP_TAGS_HEADING)
    end = text.index(_NEXT_HEADING)
    text = text[:start] + "\n" + table + "\n" + text[end:]
    text += changes_sections(filtered)
    config.REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    config.IT_FILTER_AUDIT_MD.write_text(text, encoding="utf-8")
    return filtered


# ---------------------------------------------------------------------------
# FIX 1: postings whose only IT signal was the bare tag "it"
# ---------------------------------------------------------------------------
def it_tag_only_markdown(current: pd.DataFrame, base: pd.DataFrame) -> str:
    sel = base[(base["it_reason"] == "tag") & (base["it_tag_hits"] == "it")]
    now = current.set_index("id")
    rows = []
    for r in sel.sort_values(["label", "title", "id"]).itertuples():
        c = now.loc[r.id]
        after = (f"IT ({c['it_reason']}: {c['it_title_detail'] or c['it_tag_hits']})"
                 if c["is_it"] else "non-IT")
        rows.append({"title": r.title, "company": r.company_name, "tags": _tags_str(r.tags),
                     "label": r.label, "after review": after})
    table = pd.DataFrame(rows, columns=["title", "company", "tags", "label", "after review"])
    n_still = int(table["after review"].str.startswith("IT").sum()) if len(table) else 0
    by_label = sel["label"].value_counts().to_dict()
    return "\n".join([
        "# Postings whose only IT signal was the bare tag \"it\"\n",
        "Selected from the baseline reports/it_filter_before_review.csv (filter state "
        "reviewed on 2026-10-10): IT by the tag rule only, and \"it\" was the only IT tag. "
        "The column \"after review\" is the current filter result.\n",
        f"- Postings: {len(sel)} (by label: {by_label})",
        f"- Still IT with the current filter: {n_still}; now non-IT: {len(table) - n_still}\n",
        _md_table(table),
    ])


# ---------------------------------------------------------------------------
# CHECK 4: co-occurrence of level categories inside one posting
# ---------------------------------------------------------------------------
def label_cooccurrence_markdown(flat: pd.DataFrame) -> str:
    cats = flat["job_types"].map(lambda l: [categorize(s) for s in l])
    n = {c: cats.map(lambda l, c=c: sum(x == c for x in l)) for c in (ENTRY, EXPERIENCED, STUDENT)}
    cells = [
        ("ENTRY + STUDENT", (n[ENTRY] > 0) & (n[STUDENT] > 0)),
        ("EXPERIENCED + STUDENT", (n[EXPERIENCED] > 0) & (n[STUDENT] > 0)),
        ("ENTRY + EXPERIENCED (conflict, no STUDENT)",
         (n[ENTRY] > 0) & (n[EXPERIENCED] > 0) & (n[STUDENT] == 0)),
        ("two or more ENTRY strings", n[ENTRY] >= 2),
        ("two or more EXPERIENCED strings", n[EXPERIENCED] >= 2),
    ]
    labels = flat["job_types"].map(label_posting)

    entry_mentions = int(n[ENTRY].sum())
    has_entry = n[ENTRY] > 0
    lines = [
        "# Co-occurrence of level categories in job_types\n",
        f"Over {len(flat)} unique postings. Each job_types string is categorized by "
        "src/labels.py; the label rule (student > conflict > entry > experienced > none) is "
        "unchanged, this report only counts.\n",
        "## Where the ENTRY strings go\n",
        "| quantity | count |", "|---|---|",
        f"| ENTRY strings in all job_types lists | {entry_mentions} |",
        f"| postings with at least one ENTRY string | {int(has_entry.sum())} |",
        f"| &nbsp;&nbsp;of which also STUDENT -> label student | "
        f"{int((has_entry & (labels == 'student')).sum())} |",
        f"| &nbsp;&nbsp;of which also EXPERIENCED (no STUDENT) -> label conflict | "
        f"{int((has_entry & (labels == 'conflict')).sum())} |",
        f"| &nbsp;&nbsp;label entry | {int((labels == 'entry').sum())} |",
        "",
        "Posting counts per ENTRY string (a posting can contain several): " + ", ".join(
            f"{k} {v}" for k, v in _ranked(Counter(
                s for l in flat["job_types"] for s in {x.strip().lower() for x in l}
                if categorize(s) == ENTRY))) + "\n",
        "## Co-occurrence table\n",
        "| combination | postings | label of these postings |", "|---|---|---|",
    ]
    for name, mask in cells:
        lab = labels[mask].value_counts().to_dict()
        lines.append(f"| {name} | {int(mask.sum())} | {lab if lab else '-'} |")
    lines.append("")
    for name, mask in cells:
        if not mask.any():
            continue
        lines.append(f"## Examples: {name} (up to 10, random_state=42)\n")
        sample = flat[mask].sample(n=min(10, int(mask.sum())), random_state=config.RANDOM_STATE)
        for jt in sample["job_types"]:
            lines.append(f"- {json.dumps(jt, ensure_ascii=False)} -> {label_posting(jt)}")
        lines.append("")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# CHECK 5: review list for the FINAL main rows
# ---------------------------------------------------------------------------
def review_main_markdown(main: pd.DataFrame) -> str:
    lines = [
        "# IT-filter review list for the FINAL main rows\n",
        f"FINAL main rows (non-IT, entry + experienced, de-duplicated): {len(main)}. "
        "Listed: every title containing one of the words below (substring, case-insensitive; "
        "\"ki\" and \"ai\" as whole words). A title can appear under several words. "
        "For review only; nothing was changed because of this list.\n",
    ]
    patterns = [(w, re.compile(re.escape(w), re.IGNORECASE)) for w in REVIEW_SUBSTRINGS]
    patterns += [(w, re.compile(rf"(?<!\w){w}(?!\w)", re.IGNORECASE)) for w in REVIEW_WHOLE_WORDS]
    summary, sections = [], []
    any_hit = pd.Series(False, index=main.index)
    for word, rx in patterns:
        mask = main["title"].fillna("").map(lambda t, rx=rx: bool(rx.search(t)))
        any_hit |= mask
        summary.append((word, int(mask.sum())))
        if not mask.any():
            continue
        part = main[mask].sort_values(["title", "id"])
        table = pd.DataFrame({"title": part["title"], "company": part["company_name"],
                              "tags": part["tags"].map(_tags_str), "label": part["label"]})
        sections += [f"## {word} ({int(mask.sum())})\n", _md_table(table)]
    lines += ["| word | titles |", "|---|---|"] + [f"| {w} | {c} |" for w, c in summary]
    lines += ["", f"Distinct postings listed: {int(any_hit.sum())}\n"] + sections
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# "Changes after review" section for reports/it_filter_audit.md
# ---------------------------------------------------------------------------
def changes_markdown(before: pd.DataFrame, after: pd.DataFrame, heading: str, note: str,
                     *, all_level_titles: bool = False) -> str:
    """Flips between two filter states (both with id, title, is_it, it_reason,
    it_title_detail, it_tag_hits; label taken from `before`)."""
    m = before[["id", "is_it", "it_reason", "label"]].merge(
        after[["id", "title", "is_it", "it_reason", "it_title_detail", "it_tag_hits"]],
        on="id", suffixes=("_before", "_after"))
    level = m["label"].isin(["entry", "experienced"])
    out = [f"## {heading}\n", note + "\n"]
    for name, mask in [("IT -> non-IT", m["is_it_before"] & ~m["is_it_after"]),
                       ("non-IT -> IT", ~m["is_it_before"] & m["is_it_after"])]:
        out.append(f"### {name}: {int(mask.sum())} postings "
                   f"({int((mask & level).sum())} of them entry/experienced)\n")
        if all_level_titles:
            show = m[mask & level].sort_values(["title", "id"])
            out.append("Every entry/experienced posting that flipped:\n")
        else:
            show = m[mask].sort_values(["title", "id"]).head(30)
        out.append(_md_table(pd.DataFrame({
            "title": show["title"], "label": show["label"],
            "before": show["it_reason_before"],
            "after": [f"{r} {d or t}".strip() for r, d, t in
                      zip(show["it_reason_after"], show["it_title_detail"], show["it_tag_hits"])],
        })))
    return "\n".join(out)


def changes_sections(current: pd.DataFrame) -> str:
    """'Changes after review' (baseline -> round 1) and 'Changes in round 2'
    (round 1 -> current) for reports/it_filter_audit.md."""
    base, round1 = read_baseline(), read_baseline(config.IT_ROUND1_CSV)
    text = ""
    if base is not None and round1 is not None:
        text += "\n" + changes_markdown(
            base, round1, "Changes after review",
            "Round 1: reports/it_filter_before_review.csv (state reviewed on 2026-10-10) -> "
            "reports/it_filter_after_round1.csv. Fixes: bare tag \"it\" removed (Fix 1), sales / "
            "business-development titles without an IT term stay non-IT regardless of tags "
            "(Fix 2), security title terms (Fix 3).")
    if round1 is not None:
        cur = current.assign(label=[label_posting(j) for j in current["job_types"]])
        text += "\n" + changes_markdown(
            round1, cur, "Changes in round 2",
            "reports/it_filter_after_round1.csv -> current filter. Fixes: SALES vs DEVELOPMENT "
            "exceptions and ROLE vs DOMAIN terms (Fix A), \"entwickler\" only standalone or "
            "after an IT prefix (Fix B), AI rule, new ROLE / DOMAIN terms and the tag "
            "\"helpdesk\" (Fix C).", all_level_titles=True)
    return text


# ---------------------------------------------------------------------------
# Entry/experienced postings that are IT only because of their tags
# ---------------------------------------------------------------------------
def it_tag_only_main_markdown(current: pd.DataFrame) -> str:
    level = current[current["label"].isin(["entry", "experienced"])]
    sel = level[level["it_reason"] == "tag"].sort_values(["company_name", "title", "id"])
    table = pd.DataFrame({"title": sel["title"], "company": sel["company_name"],
                          "tags": sel["tags"].map(_tags_str), "IT tags": sel["it_tag_hits"],
                          "label": sel["label"]})
    top = _ranked(Counter(t for hits in sel["it_tag_hits"] for t in hits.split(", ")), 15)
    return "\n".join([
        "# Entry/experienced postings that are IT only because of their tags\n",
        "IT by the tag rule, with no ROLE or DOMAIN term in the title (unique postings, before "
        "duplicate removal). Some of these are non-IT roles at software companies whose tags "
        "describe the company rather than the job. Nothing is changed because of this list; "
        "it is a documented limitation.\n",
        f"- Postings: {len(sel)} (by label: {sel['label'].value_counts().to_dict()})",
        "- Most frequent IT tags among them: " + ", ".join(f"{t} {c}" for t, c in top) + "\n",
        _md_table(table),
    ])


def write_review_reports(flat: pd.DataFrame, main: pd.DataFrame) -> None:
    current = labelled_filter(flat)
    base = read_baseline()
    if base is not None:
        config.IT_TAG_ONLY_REVIEW_MD.write_text(it_tag_only_markdown(current, base),
                                                encoding="utf-8")
    config.LABEL_COOCCURRENCE_MD.write_text(label_cooccurrence_markdown(flat), encoding="utf-8")
    config.IT_REVIEW_MAIN_MD.write_text(review_main_markdown(main), encoding="utf-8")
    config.IT_TAG_ONLY_MAIN_MD.write_text(it_tag_only_main_markdown(current), encoding="utf-8")


def main(argv=None) -> int:
    from src.load_raw import read_flat

    ap = argparse.ArgumentParser(description="IT-filter and label review reports")
    ap.add_argument("--freeze-baseline", action="store_true",
                    help="store the current filter result as the review baseline (once)")
    ap.add_argument("--freeze-round1", action="store_true",
                    help="store the current filter result as the round-1 state (once)")
    args = ap.parse_args(argv)
    flat = read_flat(config.FLAT_CSV)
    if args.freeze_baseline:
        freeze_baseline(flat)
        return 0
    if args.freeze_round1:
        freeze_baseline(flat, config.IT_ROUND1_CSV)
        return 0
    main_rows = pd.read_csv(config.MAIN_CSV, encoding="utf-8")
    main_rows["tags"] = main_rows["tags"].map(json.loads)
    write_review_reports(flat, main_rows)
    print("Wrote review reports")
    return 0


if __name__ == "__main__":
    sys.exit(main())
