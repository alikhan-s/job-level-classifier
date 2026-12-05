"""The app's prediction path: input checks, features of new input, and the saved bundle."""

import numpy as np
import pandas as pd
import pytest

from src import config
from src.modeling import FEATURES
from src.predict import (
    BUNDLE_PATH,
    Posting,
    _torch_compat_unpickle,
    load_bundle,
    plain_text_to_html,
    predict,
    to_frame,
    validate,
)
from src.text_prep import clean_description, clean_title


def test_title_is_required():
    errors, _ = validate(Posting(title="   ", description="Wir suchen dich."))
    assert errors and "title" in errors[0].lower()


def test_title_must_contain_letters():
    errors, _ = validate(Posting(title="12345 ---"))
    assert errors


def test_too_long_title_is_an_error():
    errors, _ = validate(Posting(title="Koch " * 100))
    assert errors


def test_missing_description_is_a_warning_not_an_error():
    errors, warnings = validate(Posting(title="Buchhalter (m/w/d)"))
    assert not errors and any("No description" in w for w in warnings)


def test_scope_warnings_for_students_and_it():
    _, w1 = validate(Posting(title="Werkstudent Marketing (m/w/d)", description="Wir suchen dich und das Team " * 20))
    _, w2 = validate(Posting(title="Senior Python Developer", description="We are looking for you and the team " * 20))
    assert any("Student" in w for w in w1)
    assert any("IT posting" in w for w in w2)


def test_plain_text_bullets_become_list_items():
    html = plain_text_to_html("Deine Aufgaben:\n- Buchhaltung\n• Reisekosten\n\nWir bieten viel.")
    assert html.count("<li>") == 2 and "<p>Wir bieten viel.</p>" in html
    assert plain_text_to_html("<p>schon HTML</p>") == "<p>schon HTML</p>"


def test_to_frame_has_model_columns():
    row = to_frame(Posting(title="Junior Controller (m/w/d)", description="Mindestens 2 Jahre Berufserfahrung.",
                           company="Firma", location="Munich, Germany", tags=["Finance"]))
    assert list(row.columns) == FEATURES + ["title", "description_text"]
    assert row.loc[0, "title_junior"] == 1 and row.loc[0, "years_min"] == 2.0
    assert row.loc[0, "city"] == "München"


@pytest.mark.raw_data
@pytest.mark.skipif(not (config.RAW_ARBEITNOW_DIR).exists(), reason="raw snapshot not present")
def test_app_features_equal_training_features_for_real_postings():
    """Raw API fields of 40 dataset postings -> app path -> exactly the stored training features."""
    from src.load_raw import load_arbeitnow
    main = pd.read_csv(config.PROCESSED_DIR / "jobs_main.csv", encoding="utf-8").set_index("id")
    raw = load_arbeitnow(verbose=False).set_index("id")
    ids = main.sample(40, random_state=0).index
    for i in ids:
        r = raw.loc[i]
        p = Posting(title=r["title"], description=r["description_html"], company=r["company_name"],
                    location=r["location"], tags=list(r["tags"]), remote=bool(r["remote"]),
                    posted_at=pd.Timestamp(int(r["created_at"]), unit="s", tz="UTC"))
        got = to_frame(p).loc[0]
        want = main.loc[i]
        for f in FEATURES:
            a, b = got[f], want[f]
            if isinstance(b, float) and np.isnan(b):
                assert pd.isna(a), (i, f)
            else:
                assert str(a) == str(b) or (isinstance(b, (int, float)) and float(a) == float(b)), (i, f, a, b)
        assert clean_title(got["title"]) == want["title"]
        assert clean_description(got["description_text"]) == want["description_text"]


@pytest.mark.model_bundle
@pytest.mark.skipif(not BUNDLE_PATH.exists(), reason="models/final_model.joblib not trained yet")
def test_saved_bundle_predicts_new_input():
    bundle = load_bundle()
    res = predict(bundle, Posting(title="Junior Sachbearbeiter Buchhaltung (m/w/d)",
                                  description="Wir suchen Berufseinsteiger mit abgeschlossener Ausbildung. "
                                              "Deine Aufgaben: Buchungen, Rechnungen, Ablage. Wir bieten dir "
                                              "eine Einarbeitung im Team und flexible Arbeitszeiten.",
                                  company="Muster GmbH", location="Berlin", tags=["Finance"]))
    assert res["ok"] and 0.0 <= res["probability_entry"] <= 1.0
    assert res["label"] in {"entry-level", "experienced"}
    assert res["model"] == bundle["final"]
    no_desc = predict(bundle, Posting(title="Head of Finance (m/w/d)"))
    assert no_desc["ok"] and no_desc["model"] == bundle["no_description"]
    bad = predict(bundle, Posting(title=""))
    assert not bad["ok"] and bad["errors"]


def test_load_bundle_handles_torch_version_without_torch(tmp_path, monkeypatch):
    import importlib.util

    import joblib
    from joblib import numpy_pickle as npk

    path = tmp_path / "bundle.joblib"
    joblib.dump({"format": 1, "final": "m", "no_description": "m", "models": {}, "versions": {"torch": "2.15.0"}}, path)

    real_find_class = npk.NumpyUnpickler.find_class
    real_find_spec = importlib.util.find_spec

    def fake_find_spec(name, *args, **kwargs):
        if name in ("torch", "sentence_transformers"):
            return None
        return real_find_spec(name, *args, **kwargs)

    monkeypatch.setattr(importlib.util, "find_spec", fake_find_spec)
    with _torch_compat_unpickle():
        assert npk.NumpyUnpickler.find_class(object(), "torch.torch_version", "TorchVersion") is str
    assert npk.NumpyUnpickler.find_class is real_find_class

    loaded = load_bundle(path)
    assert loaded["versions"]["torch"] == "2.15.0"
