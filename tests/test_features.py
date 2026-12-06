import math

import pandas as pd
import pytest

from src.features import (
    FORBIDDEN,
    assert_allowed_features,
    build_features,
    city_from_location,
    feature_names,
    feature_specs,
)

ROWS = [
    {"id": "a", "source": "arbeitnow", "title": "Junior Sales Assistant (m/w/d)",
     "company_name": " ACME GmbH ", "location": "Berlin, Germany", "remote": True,
     "tags": ["Remote", "Finance", "Junior"],
     "created_at": 1791189000,  # 2026-10-05 08:30 UTC = Mon 10:30 Berlin
     "description_html": ("<p>We are looking for a junior with first experience and a degree."
                          "</p><ul><li>Excel</li><li>English</li></ul>"
                          "<p>Find Jobs in Germany on Arbeitnow</p>")},
    {"id": "b", "source": "arbeitnow", "title": "Senior Projektleiter / Head of Operations",
     "company_name": "Bau AG", "location": "Germany", "remote": False,
     "tags": ["Management", "Engineering", "Bachelor's degree"],
     "created_at": 1791670500,  # 2026-10-10 22:15 UTC = Sun 00:15 Berlin
     "description_html": ("<p>Wir suchen dich mit mindestens 5 Jahre Berufserfahrung und "
                          "Führungserfahrung. Ein abgeschlossenes Studium ist ein Plus. "
                          "Mehrjährige Erfahrung, 3+ Jahre Erfahrung im Team.</p>")},
    {"id": "c", "source": "arbeitnow", "title": "Werkstudent Marketing Managerin (all genders)",
     "company_name": "X", "location": "Remote", "remote": False, "tags": [],
     "created_at": 1791374400,  # 2026-10-07 12:00 UTC = Wed 14:00 Berlin
     "description_html": ""},
]

EXPECTED = {
    "a": {"remote": 1, "city": "Berlin", "company": "ACME GmbH", "primary_tag": "finance",
          "n_tags": 2, "post_dow": "Mon", "post_hour": 10,
          "title_n_words": 4, "title_junior": 1, "title_senior": 0, "title_manager": 0,
          "title_assistant": 1, "title_student_word": 0, "title_gender_marker": 1,
          "desc_n_chars": 77, "desc_n_bullets": 2, "desc_lang_de": 0, "years_mentioned": 0,
          "years_min": math.nan, "n_entry_cues": 2, "n_senior_cues": 0, "n_degree_cues": 1},
    "b": {"remote": 0, "city": "unspecified", "company": "Bau AG", "primary_tag": "engineering",
          "n_tags": 2, "post_dow": "Sun", "post_hour": 0,
          "title_n_words": 6, "title_junior": 0, "title_senior": 1, "title_manager": 0,
          "title_assistant": 0, "title_student_word": 0, "title_gender_marker": 0,
          "desc_n_chars": 170, "desc_n_bullets": 0, "desc_lang_de": 1, "years_mentioned": 1,
          "years_min": 3.0, "n_entry_cues": 0, "n_senior_cues": 2, "n_degree_cues": 1},
    "c": {"remote": 0, "city": "unspecified", "company": "X", "primary_tag": "none",
          "n_tags": 0, "post_dow": "Wed", "post_hour": 14,
          "title_n_words": 5, "title_junior": 0, "title_senior": 0, "title_manager": 1,
          "title_assistant": 0, "title_student_word": 1, "title_gender_marker": 1,
          "desc_n_chars": 0, "desc_n_bullets": 0, "desc_lang_de": 0, "years_mentioned": 0,
          "years_min": math.nan, "n_entry_cues": 0, "n_senior_cues": 0, "n_degree_cues": 0},
}


@pytest.fixture(scope="module")
def feats():
    return build_features(pd.DataFrame(ROWS))


def test_columns_and_index(feats):
    assert list(feats.columns) == feature_names()
    assert list(feats.index) == ["a", "b", "c"]
    assert "source" not in feats.columns  # only one source


@pytest.mark.parametrize("row_id", ["a", "b", "c"])
def test_every_feature_value(feats, row_id):
    for col, expected in EXPECTED[row_id].items():
        got = feats.loc[row_id, col]
        if isinstance(expected, float) and math.isnan(expected):
            assert pd.isna(got), (row_id, col, got)
        else:
            assert got == expected, (row_id, col, got, expected)


def test_only_years_min_may_be_missing(feats):
    assert set(feats.columns[feats.isna().any()]) == {"years_min"}


def test_source_column_with_two_sources():
    df = pd.DataFrame(ROWS).assign(source=["arbeitnow", "jobicy", "arbeitnow"])
    f = build_features(df)
    assert "source" in f.columns and list(f["source"]) == ["arbeitnow", "jobicy", "arbeitnow"]


def test_forbidden_columns_rejected():
    with pytest.raises(AssertionError):
        assert_allowed_features(["remote", "job_types"])
    with pytest.raises(AssertionError):
        assert_allowed_features(["level_raw"])
    assert {"label", "y", "url", "slug", "collected_at_utc"} <= FORBIDDEN


def test_binary_columns_contain_only_0_and_1(feats):
    binary = [name for name, _, kind, _ in feature_specs() if kind == "binary"]
    assert binary == ["remote", "title_junior", "title_senior", "title_manager",
                      "title_assistant", "title_student_word", "title_gender_marker",
                      "desc_lang_de", "years_mentioned"]
    for col in binary:
        assert set(feats[col].unique()) <= {0, 1}, col


def test_has_degree_tag_dropped(feats):
    assert "has_degree_tag" not in feats.columns


@pytest.mark.parametrize("location, city", [
    ("Munich, Germany", "München"),
    ("MUNICH", "München"),
    ("München, Bayern", "München"),
    ("Cologne", "Köln"),
    ("Nuremberg, Bavaria", "Nürnberg"),
    ("Dusseldorf", "Düsseldorf"),
    ("duesseldorf", "Düsseldorf"),
    ("Hanover", "Hannover"),
    ("Frankfurt", "Frankfurt am Main"),
    ("Frankfurt a.M.", "Frankfurt am Main"),
    ("Frankfurt/Main, Hessen", "Frankfurt am Main"),
    ("Frankfurt (Main)", "Frankfurt am Main"),
    ("Frankfurt am Main", "Frankfurt am Main"),
    ("Frankfurt (Oder)", "Frankfurt (Oder)"),  # a different city: not merged
    ("Berlin", "Berlin"),
    ("Remote", "unspecified"),
    (None, "unspecified"),
])
def test_city_aliases(location, city):
    assert city_from_location(location) == city


@pytest.mark.parametrize("location", [
    "Homeoffice", "Home Office", "home-office", "HYBRID", "Bundesweit", "Deutschlandweit",
    "Europe", "EU", "DACH", "Remote job", "Remote Germany", "Remote in Deutschland",
    "Remote innerhalb Deutschlands", "Remote Schweiz", "Germany - Remote", "Germany (remote)",
    "Anywhere in Germany", "Remote (Deutschland)", "remote (anywhere)", "Homeoffice, Germany",
    "", "  ",
])
def test_non_place_city_markers_become_unspecified(location):
    assert city_from_location(location) == "unspecified"


@pytest.mark.parametrize("location, city", [
    ("München + Remote", "München + Remote"),         # mixed value names a city: kept
    ("Remote / Düsseldorf", "Remote / Düsseldorf"),
    ("Berlin (Hybrid)", "Berlin (Hybrid)"),
    ("Schweiz", "Schweiz"),                            # countries / states: kept
    ("Euskirchen", "Euskirchen"),                      # "EU" only as the whole value
    ("Hybridwerk Leipzig", "Hybridwerk Leipzig"),
])
def test_places_and_mixed_values_are_kept(location, city):
    assert city_from_location(location) == city
