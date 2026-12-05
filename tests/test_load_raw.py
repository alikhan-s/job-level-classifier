import hashlib
import json

import pytest

from src import build_dataset
from src.load_raw import load_arbeitnow, read_flat, save_flat, vocab_table


def job(slug, title="Buchhalter (m/w/d)", job_types=("berufserfahren",), tags=("Finance",),
        company="ACME GmbH", location="Berlin", created_at=1760000000):
    return {"slug": slug, "company_name": company, "title": title, "description": "<p>x</p>",
            "remote": False, "url": f"https://example.test/{slug}", "tags": list(tags),
            "job_types": list(job_types), "location": location, "created_at": created_at}


def write_snapshot(root, name, pages):
    folder = root / name
    folder.mkdir(parents=True)
    entries = []
    for i, jobs in enumerate(pages, start=1):
        body = json.dumps({"data": jobs, "links": {"next": None}}).encode()
        fname = f"page_{i:03d}.json"
        (folder / fname).write_bytes(body)
        entries.append({"page": i, "file": fname, "fetched_at_utc": f"{name}-p{i}",
                        "n_jobs": len(jobs), "sha256": hashlib.sha256(body).hexdigest()})
    manifest = {"collection_started_utc": name, "collection_finished_utc": name,
                "stop_reason": "no_next_link", "pages": entries}
    (folder / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return folder


def test_merge_by_slug_first_seen(tmp_path):
    write_snapshot(tmp_path, "20260102T000000Z", [[job("b", title="New title"), job("c")]])
    write_snapshot(tmp_path, "20260101T000000Z", [[job("a"), job("b")]])
    df = load_arbeitnow(tmp_path, verbose=False)
    assert list(df["id"]) == ["a", "b", "c"]
    row = df.set_index("id").loc["b"]
    assert row["title"] == "Buchhalter (m/w/d)"
    assert row["first_seen_snapshot"] == "20260101T000000Z"
    assert row["n_snapshots_seen"] == 2
    assert row["collected_at_utc"] == "20260101T000000Z-p1"
    assert row["created_at_utc"] == "2025-10-09T08:53:20Z"


def test_sha_mismatch_raises(tmp_path):
    folder = write_snapshot(tmp_path, "20260101T000000Z", [[job("a")]])
    (folder / "page_001.json").write_bytes(b'{"data": []}')
    with pytest.raises(ValueError, match="sha256"):
        load_arbeitnow(tmp_path, verbose=False)


def test_flat_roundtrip(tmp_path):
    write_snapshot(tmp_path, "20260101T000000Z", [[job("a", tags=["Café", "x"])]])
    df = load_arbeitnow(tmp_path, verbose=False)
    save_flat(df, tmp_path / "flat.csv")
    back = read_flat(tmp_path / "flat.csv")
    assert back.loc[0, "tags"] == ["Café", "x"]
    assert back.loc[0, "created_at"] == 1760000000


def test_vocab_counts_postings_once():
    v = vocab_table([["Full Time", "full  time"], ["FULL TIME"], []])
    assert v.loc[0, "normalized"] == "full time" and v.loc[0, "n_postings"] == 2
    assert json.loads(v.loc[0, "raw_spellings"]) == ["FULL TIME", "Full Time", "full  time"]


def test_dedupe_keeps_earliest_and_drops_conflicts():
    import pandas as pd
    df = pd.DataFrame([
        {"id": "a", "company_name": "ACME", "title": "Koch", "location": "Berlin",
         "created_at": 20, "label": "entry"},
        {"id": "b", "company_name": "acme ", "title": "koch", "location": "berlin",
         "created_at": 10, "label": "entry"},
        {"id": "c", "company_name": "X", "title": "Koch", "location": "Berlin",
         "created_at": 5, "label": "entry"},
        {"id": "d", "company_name": "x", "title": "KOCH", "location": "Berlin",
         "created_at": 6, "label": "experienced"},
        {"id": "e", "company_name": "Y", "title": "Koch", "location": "Berlin",
         "created_at": 1, "label": "experienced"},
    ])
    kept, stats = build_dataset.dedupe(df)
    assert sorted(kept["id"]) == ["b", "e"]
    assert stats == {"dup_groups": 1, "dup_rows_removed": 1, "conflict_groups": 1,
                     "conflict_rows": 2}


def test_missing_raw_snapshots_raise_clear_error(tmp_path):
    with pytest.raises(FileNotFoundError, match=r"python -m src\.collect_arbeitnow"):
        load_arbeitnow(tmp_path / "missing_raw", verbose=False)


def test_missing_flat_csv_raises_clear_error(tmp_path):
    with pytest.raises(FileNotFoundError, match=r"python -m src\.collect_arbeitnow"):
        read_flat(tmp_path / "arbeitnow_flat.csv")


def test_build_dataset_without_raw_snapshots_prints_collect_hint(tmp_path, monkeypatch, capsys):
    from src import config
    monkeypatch.setattr(config, "RAW_ARBEITNOW_DIR", tmp_path / "empty_raw")
    assert build_dataset.main([]) == 1
    out = capsys.readouterr().out
    assert "python -m src.collect_arbeitnow" in out
