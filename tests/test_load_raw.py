import hashlib
import json

import pytest

from src import build_dataset, config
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


def test_build_dataset_end_to_end(tmp_path, monkeypatch, capsys):
    raw = tmp_path / "raw"
    write_snapshot(raw, "20260101T000000Z", [[
        job("a1", job_types=["Full Time", "berufserfahren"]),
        job("a2", title="Koch", job_types=["entry"]),
        job("a3", title="Koch", job_types=["entry"], created_at=1),  # duplicate of a2
        job("a4", title="Senior Java Developer", job_types=["senior"]),  # IT
        job("a5", title="Werkstudent Marketing", job_types=["Working student"]),
        job("a6", title="Kellner", job_types=["Full Time"]),  # none
    ]])
    for name in ["REPORTS_DIR", "PROCESSED_DIR", "INTERIM_DIR"]:
        monkeypatch.setattr(config, name, tmp_path / name.lower())
    monkeypatch.setattr(config, "RAW_ARBEITNOW_DIR", raw)
    for attr, base, fname in [
        ("FLAT_CSV", "interim_dir", "flat.csv"), ("MAIN_CSV", "processed_dir", "main.csv"),
        ("STUDENTS_CSV", "processed_dir", "students.csv"),
        ("VOCAB_JOB_TYPES_CSV", "reports_dir", "vjt.csv"),
        ("VOCAB_TAGS_CSV", "reports_dir", "vt.csv"),
        ("JOB_TYPES_MAPPING_CSV", "reports_dir", "map.csv"),
        ("IT_FILTER_AUDIT_MD", "reports_dir", "audit.md"),
        ("COLLECTION_REPORT_MD", "reports_dir", "report.md"),
        ("IT_BASELINE_CSV", "reports_dir", "baseline.csv"),
        ("IT_TAG_ONLY_REVIEW_MD", "reports_dir", "it_tag_only.md"),
        ("LABEL_COOCCURRENCE_MD", "reports_dir", "cooc.md"),
        ("IT_REVIEW_MAIN_MD", "reports_dir", "review_main.md"),
        ("IT_ROUND1_CSV", "reports_dir", "round1.csv"),
        ("IT_TAG_ONLY_MAIN_MD", "reports_dir", "tag_only_main.md"),
        ("LEAKAGE_CHECKS_MD", "reports_dir", "leakage.md"),
    ]:
        monkeypatch.setattr(config, attr, tmp_path / base / fname)
    assert build_dataset.main([]) == 0
    import pandas as pd
    main = pd.read_csv(config.MAIN_CSV)
    assert sorted(main["id"]) == ["a1", "a3"]
    assert dict(zip(main["id"], main["y"])) == {"a1": 0, "a3": 1}
    assert "job_types" not in main.columns
    students = pd.read_csv(config.STUDENTS_CSV)
    assert list(students["id"]) == ["a5"] and list(students["y"]) == [1]
    report = config.COLLECTION_REPORT_MD.read_text(encoding="utf-8")
    assert "| **FINAL main rows** | **2** |" in report
    assert "NOT reached" in report
    assert (tmp_path / "reports_dir" / "cooc.md").exists()
    assert (tmp_path / "reports_dir" / "review_main.md").exists()
    assert not (tmp_path / "reports_dir" / "it_tag_only.md").exists()  # no baseline frozen
    assert (tmp_path / "reports_dir" / "leakage.md").exists()
    assert (tmp_path / "reports_dir" / "tag_only_main.md").exists()
