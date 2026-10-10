import pytest

from src.text_utils import (count_cues, count_list_items, detect_language,
                            extract_years_experience, html_to_text)


def test_html_to_text_removes_tags_unescapes_and_drops_footer():
    html = ("<p>Sales &amp; Marketing <b>Team</b></p><ul><li>A</li><li>B</li></ul>"
            "<p>Find more English Speaking Jobs in Germany on Arbeitnow</p>")
    assert html_to_text(html) == "Sales & Marketing Team A B"


def test_html_to_text_double_escaped_entity_and_linked_footer():
    html = ('<p>R&amp;amp;D</p><p>Find <a href="https://www.arbeitnow.com">Jobs in Germany</a>'
            ' on Arbeitnow</a>')
    assert html_to_text(html) == "R&D"


def test_html_to_text_missing():
    assert html_to_text(None) == "" and html_to_text(float("nan")) == ""


def test_count_list_items():
    assert count_list_items("<ul><li>a</li><li>b</li></ul><ol><li>c</li></ol>") == 3
    assert count_list_items("") == 0


@pytest.mark.parametrize("text, expected", [
    ("at least 3 years of experience", [3]),
    ("7+ years of experience in Data Science", [7]),
    ("Mindestens 4–5 Jahre Berufserfahrung", [4]),
    ("mindestens 5 Jahre Erfahrung im Produktmanagement", [5]),
    ("Founded in 2007, we have 20 years of history", []),
    ("30 vacation days", []),
    ("3-5 years of relevant experience", [3]),
    ("min. 2 Jahre Berufserfahrung", [2]),
    ("2 Jahre Elternzeit", []),  # no experience word nearby
    ("three years of experience", []),  # number words are not handled
])
def test_extract_years_experience(text, expected):
    assert extract_years_experience(text) == expected


def test_detect_language():
    de = ("Wir suchen eine motivierte Person für unser Team in Berlin. Die Stelle ist ab sofort "
          "zu besetzen und bietet flexible Arbeitszeiten mit Homeoffice oder vor Ort.")
    en = ("We are looking for a motivated person to join our team in Berlin. The role is "
          "available now and you will work with the sales team on our products.")
    assert detect_language(de) == "de"
    assert detect_language(en) == "en"
    assert detect_language("") == "en"  # a tie gives "en"


def test_count_cues_counts_distinct_phrases_once():
    text = "Junior role, junior team. Entry level. Entry-level as well. Seniority not needed."
    assert count_cues(text, ["junior", "entry level", "entry-level", "senior"]) == 3
