"""The shared model code of the Final (src/modeling.py)."""

import numpy as np
import pandas as pd
from sklearn.model_selection import TunedThresholdClassifierCV

from src import modeling as M


def test_registry_names_are_unique_and_complete():
    a, b = M.candidates(), M.no_description_candidates()
    assert not set(a) & set(b)
    for spec in {**a, **b}.values():
        assert {"make", "tuned", "inputs", "kind", "description"} <= set(spec)
        assert spec["inputs"] in {"all", "title"} and spec["kind"] in {"structured", "text", "combined"}


def test_build_wraps_tuned_models_in_the_threshold_search():
    spec = M.candidates()["TF-IDF + LR"]
    assert isinstance(M.build(spec), TunedThresholdClassifierCV)
    assert not isinstance(M.build(M.candidates()["RF structured (Endterm, threshold 0.5)"]), TunedThresholdClassifierCV)
    assert M.THRESHOLD_GRID.min() == 0.02 and M.THRESHOLD_GRID.max() == 0.98


def test_endterm_forest_settings():
    rf = M.make_structured_rf().named_steps["model"]
    assert (rf.n_estimators, rf.max_depth, rf.max_features, rf.class_weight, rf.random_state) == \
        (300, None, "sqrt", "balanced", 42)


def test_no_description_models_ignore_the_description():
    """A model for postings without a description must give the same answer whatever the description says."""
    rng = np.random.default_rng(0)
    n = 80
    df = pd.DataFrame({f: rng.integers(0, 2, n) for f in M.FEATURES})
    for f in M.FEATURES:
        if M.TYPE_OF[f] == "categorical":
            df[f] = rng.choice(["a", "b", "c"], n)
    df["title"] = rng.choice(["Junior Koch", "Senior Koch", "Leiter Lager", "Trainee Vertrieb"], n)
    df["description_text"] = "Wir suchen dich"
    y = pd.Series((df["title"].str.contains("Junior|Trainee")).astype(int))
    model = M.make_tfidf_lr(description=False).fit(df, y)
    other = df.assign(description_text="ganz anderer Text mit vielen Wörtern",
                      desc_n_chars=9999, n_entry_cues=5)
    assert np.allclose(model.predict_proba(df), model.predict_proba(other))
    rf_ab = M.make_structured_rf(groups="AB").fit(df, y)
    assert np.allclose(rf_ab.predict_proba(df), rf_ab.predict_proba(other))


def test_split_fingerprint_is_checked():
    train, test = M.load_split_data()
    assert len(train) == 1408 and len(test) == 353
    assert int(train["y"].sum()) == 188 and int(test["y"].sum()) == 47
