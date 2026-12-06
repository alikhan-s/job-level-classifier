"""Fit the models used by the app on the 1408 training rows and save them.

Reads the decision that the Final notebook saved before it loaded the test rows
(reports/chosen_model_final.json): the final model, the model for postings without a
description, and the models the app shows next to it for comparison. Every model is
built from the registry in src/modeling.py, fitted on the training rows of the saved
split only, and stored with its decision threshold in models/final_model.joblib.
models/model_card.json describes the bundle (scores copied from the notebook's results).

Run from the project folder (needs data/processed/ and, for e5 models, the embedding cache):
    python -m src.train_final
"""

import json
import platform
import time
from pathlib import Path

import joblib
import pandas as pd
from joblib import Parallel, delayed

from src import config
from src.modeling import (
    RANDOM_STATE,
    SPLIT_FINGERPRINT,
    all_columns,
    build,
    candidates,
    load_split_data,
    no_description_candidates,
)

ROOT = Path(config.PROJECT_ROOT)
DECISION = ROOT / "reports" / "chosen_model_final.json"
RESULTS = ROOT / "reports" / "final_results.csv"
MODEL_DIR = ROOT / "models"


def versions() -> dict:
    out = {"python": platform.python_version()}
    for mod in ["numpy", "pandas", "sklearn", "torch", "transformers", "sentence_transformers", "streamlit"]:
        try:
            out[mod] = str(__import__(mod).__version__)
        except Exception:  # noqa: BLE001 - optional packages
            out[mod] = None
    return out


def fit_bundle(decision: dict, train: pd.DataFrame | None = None, verbose: bool = True) -> dict:
    """Fit every model named in the decision on the training rows. Returns the bundle (not saved)."""
    if train is None:
        train, _ = load_split_data()
    X, y = train[all_columns()], train["y"]
    registry = {**candidates(), **no_description_candidates()}
    names = list(dict.fromkeys([decision["final"], decision["no_description"], *decision.get("app_models", [])]))

    def fit_one(name):
        t0 = time.time()
        est = build(registry[name]).fit(X, y)
        return name, est, time.time() - t0

    models = {}
    for name, est, seconds in Parallel(n_jobs=min(len(names), 8))(delayed(fit_one)(n) for n in names):
        spec = registry[name]
        thr = float(est.best_threshold_) if spec["tuned"] else 0.5
        models[name] = {"estimator": est, "threshold": thr, "inputs": spec["inputs"], "kind": spec["kind"],
                        "description": spec["description"]}
        if verbose:
            print(f"fitted {name!r} in {seconds:.0f} s, threshold {thr:.2f}")
    return {"format": 1, "final": decision["final"], "no_description": decision["no_description"],
            "models": models, "training_rows": int(len(train)), "training_entry_level": int(y.sum()),
            "split_fingerprint": SPLIT_FINGERPRINT, "random_state": RANDOM_STATE, "versions": versions(),
            "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}


def model_card(bundle: dict, decision: dict) -> dict:
    results = pd.read_csv(RESULTS, index_col=0) if RESULTS.exists() else None
    card = {k: bundle[k] for k in ["final", "no_description", "training_rows", "training_entry_level",
                                   "split_fingerprint", "random_state", "versions", "created_utc"]}
    card["question"] = "Is a non-IT job posting entry-level (1) or experienced (0)?"
    card["output"] = ("probability that the posting is entry-level; the label is 'entry-level' when the "
                      "probability is at least the model's threshold, which was chosen on the training folds")
    card["models"] = {}
    for name, m in bundle["models"].items():
        entry = {"description": m["description"], "inputs": m["inputs"], "threshold": round(m["threshold"], 2)}
        if results is not None and name in results.index:
            entry["scores"] = {k: round(float(v), 4) for k, v in results.loc[name].items()
                               if isinstance(v, (int, float)) and pd.notna(v)}
        card["models"][name] = entry
    card["decision_file"] = "reports/chosen_model_final.json"
    card["intended_use"] = ("Suggest candidate entry-level postings to a person, for example to fill an empty "
                            "level field on a job board. Not for automatic labelling without review.")
    card["limitations"] = decision.get("limitations", [])
    try:
        from src.text_embed import MODEL_NAME, MODEL_REVISION
        card["pretrained_encoder"] = {"name": MODEL_NAME, "revision": MODEL_REVISION, "licence": "MIT"}
    except Exception:  # noqa: BLE001
        pass
    return card


def save(bundle: dict, decision: dict, model_dir: Path = MODEL_DIR) -> Path:
    model_dir.mkdir(parents=True, exist_ok=True)
    path = model_dir / "final_model.joblib"
    joblib.dump(bundle, path, compress=3)
    (model_dir / "model_card.json").write_text(json.dumps(model_card(bundle, decision), indent=2, ensure_ascii=False),
                                               encoding="utf-8")
    return path


def main() -> int:
    decision = json.loads(DECISION.read_text(encoding="utf-8"))
    path = save(fit_bundle(decision), decision)
    print(f"saved {path.relative_to(ROOT)} ({path.stat().st_size / 1e6:.1f} MB) and models/model_card.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
