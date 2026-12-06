"""Reports written by the build (python -m src.build_dataset).

- reports/job_types_mapping.csv: every job_types string with its category
- reports/it_filter_audit.md: the non-IT rule, counts and random samples
- reports/label_cooccurrence.md: how level categories combine inside a posting
- reports/it_tag_only_main.md: entry/experienced postings that are IT only by their tags

Ties are sorted alphabetically so that re-running the build gives identical
files (set iteration order differs between Python processes). The label column
is only used for reporting; the IT filter never sees it.

Run:  python -m src.reports   (needs data/interim/arbeitnow_flat.csv)
"""

import json
import sys
from collections import Counter

import pandas as pd

from src import config
from src.it_filter import _md_table, apply_filter, audit_markdown
from src.labels import ENTRY, EXPERIENCED, KEYWORDS, STUDENT, categorize, label_posting, mapping_table
from src.text_utils import normalize


def labelled_filter(flat: pd.DataFrame) -> pd.DataFrame:
    out = apply_filter(flat)
    out["label"] = [label_posting(j) for j in out["job_types"]]
    return out


def _tags_str(tags) -> str:
    return ", ".join(tags)


def _ranked(counter: Counter, n: int | None = None) -> list[tuple]:
    """Counter items by count (descending), ties alphabetical."""
    items = sorted(counter.items(), key=lambda kv: (-kv[1], str(kv[0])))
    return items if n is None else items[:n]


# ---------------------------------------------------------------------------
# Target mapping and IT-filter audit
# ---------------------------------------------------------------------------
def deterministic_mapping_table(job_types_lists) -> pd.DataFrame:
    """labels.mapping_table with a deterministic matched_keyword: among the
    keywords of the assigned category that match, the longest one, ties
    alphabetical (labels.classify_string prefers the longest keyword too, but
    breaks ties in set order). Categories and rules are unchanged."""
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
    table recomputed with alphabetical tie order."""
    filtered = apply_filter(flat)
    text = audit_markdown(filtered)
    counts: Counter = Counter()
    for tags in filtered.loc[~filtered["is_it"], "tags"]:
        counts.update({normalize(t) for t in tags})
    table = _md_table(pd.DataFrame(_ranked(counts, 40), columns=["tag", "n_postings"]))
    start = text.index(_TOP_TAGS_HEADING) + len(_TOP_TAGS_HEADING)
    end = text.index(_NEXT_HEADING)
    text = text[:start] + "\n" + table + "\n" + text[end:]
    config.REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    config.IT_FILTER_AUDIT_MD.write_text(text, encoding="utf-8")
    return filtered


# ---------------------------------------------------------------------------
# Co-occurrence of level categories inside one posting
# ---------------------------------------------------------------------------
def label_cooccurrence_markdown(flat: pd.DataFrame) -> str:
    cats = flat["job_types"].map(lambda vals: [categorize(s) for s in vals])
    n = {c: cats.map(lambda vals, c=c: sum(x == c for x in vals)) for c in (ENTRY, EXPERIENCED, STUDENT)}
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
                s for vals in flat["job_types"] for s in {x.strip().lower() for x in vals}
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


def write_label_and_tag_reports(flat: pd.DataFrame) -> None:
    config.LABEL_COOCCURRENCE_MD.write_text(label_cooccurrence_markdown(flat), encoding="utf-8")
    config.IT_TAG_ONLY_MAIN_MD.write_text(it_tag_only_main_markdown(labelled_filter(flat)),
                                          encoding="utf-8")


def main() -> int:
    from src.load_raw import read_flat

    flat = read_flat(config.FLAT_CSV)
    write_mapping_report(flat)
    write_audit(flat)
    write_label_and_tag_reports(flat)
    print("Wrote the reports in reports/")
    return 0


if __name__ == "__main__":
    sys.exit(main())
