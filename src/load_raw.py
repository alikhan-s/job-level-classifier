"""Flatten all raw Arbeitnow snapshots into one table (one row per slug).

Run:  python -m src.load_raw
Writes data/interim/arbeitnow_flat.csv, reports/vocab_job_types.csv and
reports/vocab_tags.csv.
"""

import hashlib
import json
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from src import config
from src.text_utils import normalize

COLUMNS = [
    "id", "source", "slug", "title", "company_name", "location", "remote", "tags",
    "job_types", "created_at", "created_at_utc", "url", "description_html",
    "first_seen_snapshot", "n_snapshots_seen", "collected_at_utc",
]
LIST_COLUMNS = ["tags", "job_types"]


def snapshot_dirs(raw_root: Path) -> list[Path]:
    """Snapshot folders, oldest first (folder names are UTC timestamps)."""
    raw_root = Path(raw_root)
    if not raw_root.exists():
        return []
    return sorted(p for p in raw_root.iterdir() if p.is_dir() and (p / "manifest.json").exists())


def read_manifest(snapshot: Path) -> dict:
    return json.loads((snapshot / "manifest.json").read_text(encoding="utf-8"))


def iter_verified_pages(snapshot: Path):
    """Yield (page_entry, payload) for each page, after checking its sha256."""
    manifest = read_manifest(snapshot)
    for entry in sorted(manifest.get("pages", []), key=lambda p: p["page"]):
        path = snapshot / entry.get("file", f"page_{entry['page']:03d}.json")
        if not path.exists():
            raise FileNotFoundError(f"{path} is listed in the manifest but missing")
        body = path.read_bytes()
        digest = hashlib.sha256(body).hexdigest()
        if digest != entry["sha256"]:
            raise ValueError(f"sha256 mismatch for {path}: manifest {entry['sha256']}, "
                             f"file {digest}")
        yield entry, json.loads(body)


def _as_list(value) -> list:
    if value is None:
        return []
    if isinstance(value, list):
        return [str(v) for v in value]
    return [str(value)]


def _to_utc_iso(ts) -> str | None:
    if ts is None:
        return None
    return datetime.fromtimestamp(int(ts), tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def load_arbeitnow(raw_root: Path | None = None, *, verbose: bool = True) -> pd.DataFrame:
    """One row per slug across all snapshots, keeping the first time it was seen."""
    raw_root = config.RAW_ARBEITNOW_DIR if raw_root is None else raw_root
    snaps = snapshot_dirs(raw_root)
    if not snaps:
        raise FileNotFoundError(
            f"No raw snapshots found in {raw_root}. "
            "Collect them first with: python -m src.collect_arbeitnow"
        )
    rows: dict[str, dict] = {}
    seen_in: dict[str, set] = defaultdict(set)
    n_objects = 0
    for snapshot in snaps:
        for entry, payload in iter_verified_pages(snapshot):
            for job in payload.get("data") or []:
                n_objects += 1
                slug = job.get("slug")
                if not slug:
                    continue
                seen_in[slug].add(snapshot.name)
                if slug in rows:
                    continue
                created_at = job.get("created_at")
                rows[slug] = {
                    "id": slug,
                    "source": "arbeitnow",
                    "slug": slug,
                    "title": job.get("title"),
                    "company_name": job.get("company_name"),
                    "location": job.get("location"),
                    "remote": bool(job.get("remote")),
                    "tags": _as_list(job.get("tags")),
                    "job_types": _as_list(job.get("job_types")),
                    "created_at": int(created_at) if created_at is not None else None,
                    "created_at_utc": _to_utc_iso(created_at),
                    "url": job.get("url"),
                    "description_html": job.get("description"),
                    "first_seen_snapshot": snapshot.name,
                    "collected_at_utc": entry.get("fetched_at_utc"),
                }
    df = pd.DataFrame(list(rows.values()), columns=[c for c in COLUMNS if c != "n_snapshots_seen"])
    df.insert(COLUMNS.index("n_snapshots_seen"), "n_snapshots_seen",
              [len(seen_in[s]) for s in df["slug"]])
    df["created_at"] = df["created_at"].astype("Int64")
    if verbose:
        print(f"Job objects across all pages: {n_objects}")
        print(f"Unique slugs:                 {len(df)}")
    return df


def save_flat(df: pd.DataFrame, path: Path | None = None) -> None:
    path = config.FLAT_CSV if path is None else path
    out = df.copy()
    for col in LIST_COLUMNS:
        out[col] = out[col].map(lambda v: json.dumps(v, ensure_ascii=False))
    path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(path, index=False, encoding="utf-8")


def read_flat(path: Path | None = None) -> pd.DataFrame:
    path = config.FLAT_CSV if path is None else Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Collect raw snapshots (`python -m src.collect_arbeitnow`) "
            "and run `python -m src.load_raw` (or `python -m src.build_dataset`) first."
        )
    df = pd.read_csv(path, encoding="utf-8")
    for col in LIST_COLUMNS:
        df[col] = df[col].map(json.loads)
    df["created_at"] = df["created_at"].astype("Int64")
    return df


def vocab_table(lists) -> pd.DataFrame:
    """normalized string, raw spellings seen, number of postings containing it."""
    spellings: dict[str, set] = defaultdict(set)
    counts: Counter = Counter()
    for values in lists:
        seen = set()
        for raw in values:
            key = normalize(raw)
            if not key:
                continue
            spellings[key].add(raw)
            seen.add(key)
        counts.update(seen)
    out = pd.DataFrame({
        "normalized": list(counts),
        "raw_spellings": [json.dumps(sorted(spellings[k]), ensure_ascii=False) for k in counts],
        "n_postings": [counts[k] for k in counts],
    }, columns=["normalized", "raw_spellings", "n_postings"])
    return out.sort_values(["n_postings", "normalized"], ascending=[False, True],
                           ignore_index=True)


def write_vocab_reports(df: pd.DataFrame) -> None:
    config.REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    vocab_table(df["job_types"]).to_csv(config.VOCAB_JOB_TYPES_CSV, index=False, encoding="utf-8")
    vocab_table(df["tags"]).to_csv(config.VOCAB_TAGS_CSV, index=False, encoding="utf-8")


def main() -> int:
    if not snapshot_dirs(config.RAW_ARBEITNOW_DIR):
        print(
            f"No raw snapshots found in {config.RAW_ARBEITNOW_DIR}. "
            "Run `python -m src.collect_arbeitnow` first. Nothing written.",
            file=sys.stderr,
        )
        return 1
    df = load_arbeitnow(config.RAW_ARBEITNOW_DIR)
    save_flat(df)
    write_vocab_reports(df)
    print(f"Saved {config.FLAT_CSV.relative_to(config.PROJECT_ROOT)}, "
          f"{config.VOCAB_JOB_TYPES_CSV.relative_to(config.PROJECT_ROOT)}, "
          f"{config.VOCAB_TAGS_CSV.relative_to(config.PROJECT_ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
