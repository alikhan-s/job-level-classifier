import numpy as np
import pandas as pd

from src.text_prep import clean_texts, contact_counts, mask_contacts


def test_masks_phone_email_and_links():
    s = "Ruf an: +49 (0)30 123 456-7 oder 0179 / 5154709, Mail hr.team@firma-x.de, www.firma.de/jobs"
    out = mask_contacts(s)
    assert "PHONE" in out and "EMAIL" in out and "URL" in out
    assert "5154709" not in out and "firma-x" not in out


def test_keeps_salaries_years_and_ordinary_numbers():
    s = "Gehalt 45.000 - 55.000 EUR, Projektleiter | 100.000 - 140.000 €, seit 2007, 3-5 Jahre Erfahrung"
    assert mask_contacts(s) == s


def test_missing_text_becomes_empty_string():
    assert mask_contacts(None) == ""
    assert mask_contacts(np.nan) == ""


def test_clean_texts_keeps_index_and_only_text_columns():
    df = pd.DataFrame({"title": ["A (m/w/d)", "B"], "description_text": ["call 030 1234567 now", None],
                       "years_min": [1, 2]}, index=[5, 9])
    out = clean_texts(df)
    assert list(out.columns) == ["title", "description_text"]
    assert list(out.index) == [5, 9]
    assert out.loc[5, "description_text"] == "call PHONE now"
    assert out.loc[9, "description_text"] == ""


def test_contact_counts_shape():
    df = pd.DataFrame({"title": ["x"], "description_text": ["mail a@b.de"]})
    c = contact_counts(df)
    assert c.loc["e-mail", "description_text"] == 1 and c.loc["e-mail", "title"] == 0
