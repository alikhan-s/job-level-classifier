"""End-to-end build in a temporary directory (synthetic raw snapshots)."""

import json
from pathlib import Path

import pandas as pd
import pytest

from src import build_dataset, config
from tests.test_load_raw import job, write_snapshot

TITLES = ["Junior Buchhalter {i} (m/w/d)", "Senior Koch {i}", "Marketing Manager {i} (w/m/d)",
          "Assistenz Empfang {i}", "Werkstudent Lager {i} (m/w/d)"]
LOCATIONS = ["Berlin, Germany", "Hamburg", "Germany", "München, Bayern"]
TAGS = [["Finance"], ["Marketing", "Remote"], ["Engineering", "Bachelor's degree"], []]
DESCRIPTIONS = [
    "<p>We are looking for you and our team. You need at least 3 years of experience and a "
    "degree.</p><ul><li>a</li><li>b</li></ul>",
    "<p>Wir suchen dich und das Team mit mindestens 5 Jahre Berufserfahrung oder als "
    "Berufseinsteiger mit Studium.</p>",
    "<p>Join us as a junior. A senior track record is welcome.</p>",
]


def main_jobs(n=20, prefix="m"):
    jobs = []
    for i in range(n):
        j = job(f"{prefix}{i}", title=TITLES[i % 5].format(i=i),
                job_types=["entry"] if i % 2 == 0 else ["berufserfahren"],
                tags=TAGS[i % 4], company=f"Firma {i % 3}", location=LOCATIONS[i % 4],
                created_at=1791189000 + i * 3700 * 7)
        j["remote"] = i % 3 == 0
        j["description"] = DESCRIPTIONS[i % 3]
        jobs.append(j)
    return jobs


@pytest.fixture
def isolated(tmp_path, monkeypatch):
    """Point every data/report path in src.config into tmp_path."""
    for name, value in vars(config).copy().items():
        if isinstance(value, Path) and value != config.PROJECT_ROOT \
                and value.is_relative_to(config.PROJECT_ROOT):
            monkeypatch.setattr(config, name, tmp_path / value.relative_to(config.PROJECT_ROOT))
    jobs = main_jobs() + [
        job("s1", title="Werkstudent Marketing", job_types=["Working student"]),
        job("s2", title="Praktikum HR", job_types=["Praktikum"]),
        job("it1", title="Senior Java Developer", job_types=["senior"]),
        job("none1", title="Kellner", job_types=["Full Time"]),
    ]
    write_snapshot(config.RAW_ARBEITNOW_DIR, "20261010T040328Z", [jobs])
    return tmp_path


def test_build_end_to_end(isolated):
    assert build_dataset.main([]) == 0
    main = pd.read_csv(config.MAIN_CSV)
    students = pd.read_csv(config.STUDENTS_CSV)
    split = pd.read_csv(config.SPLIT_CSV)
    feature_cols = [c["name"] for c in json.loads(config.FEATURE_COLUMNS_JSON.read_text("utf-8"))]
    assert len(main) == 20 and sorted(students["id"]) == ["s1", "s2"]
    assert not set(main["id"]) & set(students["id"])  # disjoint
    assert list(main.columns[:11]) == ["id", "source", "title", "company_name", "location",
                                       "tags", "created_at_utc", "url", "description_text",
                                       "label", "y"]
    assert list(main.columns[11:]) == feature_cols
    assert "job_types" not in main.columns and set(students["y"]) == {1}
    assert sorted(split["id"]) == sorted(main["id"]) and (split["split"] == "test").sum() == 4
    assert config.DATASET_REPORT_MD.exists()


def test_split_not_overwritten_without_resplit(isolated):
    assert build_dataset.main([]) == 0
    split = pd.read_csv(config.SPLIT_CSV)
    # hand-edit: swap one train and one test row of the same class (still valid)
    y = pd.read_csv(config.MAIN_CSV).set_index("id")["y"]
    split["y"] = split["id"].map(y)
    tr = split[(split["split"] == "train") & (split["y"] == 1)].index[0]
    te = split[(split["split"] == "test") & (split["y"] == 1)].index[0]
    split.loc[[tr, te], "split"] = ["test", "train"]
    split[["id", "split"]].to_csv(config.SPLIT_CSV, index=False)
    edited = config.SPLIT_CSV.read_bytes()

    assert build_dataset.main([]) == 0
    assert config.SPLIT_CSV.read_bytes() == edited  # kept

    assert build_dataset.main(["--resplit"]) == 0
    assert config.SPLIT_CSV.read_bytes() != edited  # regenerated only with --resplit


def test_changed_ids_stop_the_build(isolated):
    assert build_dataset.main([]) == 0
    before = config.MAIN_CSV.read_bytes()
    new = main_jobs(2, prefix="new")
    for j in new:  # a different company, so they are not exact duplicates
        j["company_name"] = "Neue Firma"
    write_snapshot(config.RAW_ARBEITNOW_DIR, "20261011T040328Z", [new])
    assert build_dataset.main([]) == 3  # SplitMismatchError
    assert config.MAIN_CSV.read_bytes() == before  # outputs untouched


def test_make_or_check_split_is_deterministic(tmp_path):
    ids = [f"id{i}" for i in range(50)]
    y = [1 if i % 5 == 0 else 0 for i in range(50)]
    a = build_dataset.make_or_check_split(ids, y, tmp_path / "a.csv")
    b = build_dataset.make_or_check_split(list(reversed(ids)), list(reversed(y)),
                                          tmp_path / "b.csv")
    assert a.equals(b) and (a["split"] == "test").sum() == 10


def test_built_binary_columns_are_0_1(isolated):
    assert build_dataset.main([]) == 0
    main = pd.read_csv(config.MAIN_CSV)
    specs = json.loads(config.FEATURE_COLUMNS_JSON.read_text("utf-8"))
    binary = [c["name"] for c in specs if c["type"] == "binary"]
    assert len(binary) == 9 and "has_degree_tag" not in [c["name"] for c in specs]
    for col in binary:
        assert set(main[col].unique()) <= {0, 1}, col
