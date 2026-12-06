"""Prediction for one new posting (used by the app and by the command line).

Path of a prediction, step by step:
1. validate(): check the raw input (title required, lengths, scope warnings).
2. to_frame(): turn the raw fields into the same columns as jobs_main.csv, using the
   project's own code -- src.text_utils.html_to_text for the description and
   src.features.build_features for the 22 structured features.
3. The saved bundle (models/final_model.joblib, written by src/train_final.py) holds
   fitted scikit-learn pipelines; each one applies its own saved preprocessing
   (imputation, scaling, one-hot encoding, contact masking, TF-IDF / embeddings).
4. The probability of entry-level is compared with the threshold that was chosen on the
   training folds and saved with the model.

Run from the project folder:
    python -m src.predict --title "Junior Sales Manager (m/w/d)" --description-file ad.txt
"""

import argparse
import html
import importlib.util
import json
import re
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from joblib import numpy_pickle as _joblib_np

from src import config
from src.features import build_features
from src.it_filter import is_it
from src.text_utils import _DE_STOP, _EN_STOP, _WORD, html_to_text, normalize

BUNDLE_PATH = Path(config.PROJECT_ROOT) / "models" / "final_model.joblib"
MAX_TITLE = 250
MAX_DESCRIPTION = 50_000
SHORT_DESCRIPTION = 200          # the shortest description in our data has 324 characters
_HTML_TAG = re.compile(r"<\s*/?\s*(p|br|li|ul|ol|div|span|strong|b|h\d)\b[^>]*>", re.IGNORECASE)
_BULLET = re.compile(r"^\s*(?:[-*•–●▪]|\d{1,2}[.)])\s+")


@dataclass
class Posting:
    """Raw fields of a posting, as a person would type or paste them."""
    title: str
    description: str = ""
    company: str = ""
    location: str = ""
    tags: list = field(default_factory=list)
    remote: bool = False
    posted_at: pd.Timestamp | None = None     # default: now


def parse_tags(text) -> list[str]:
    if isinstance(text, (list, tuple)):
        items = text
    else:
        items = str(text or "").split(",")
    return [t.strip() for t in items if str(t).strip()][:30]


def plain_text_to_html(text: str) -> str:
    """Pasted plain text -> simple HTML, so that bullet lines count as <li> like on Arbeitnow."""
    if _HTML_TAG.search(text):
        return text                                   # already HTML
    out, in_list = [], False
    for line in text.splitlines():
        if not line.strip():
            continue
        if _BULLET.match(line):
            if not in_list:
                out.append("<ul>")
                in_list = True
            out.append(f"<li>{html.escape(_BULLET.sub('', line).strip())}</li>")
        else:
            if in_list:
                out.append("</ul>")
                in_list = False
            out.append(f"<p>{html.escape(line.strip())}</p>")
    if in_list:
        out.append("</ul>")
    return "\n".join(out)


def validate(p: Posting) -> tuple[list[str], list[str]]:
    """(errors, warnings). An error stops the prediction; a warning is shown next to it."""
    errors, warnings = [], []
    title = (p.title or "").strip()
    if not title:
        errors.append("The job title is required.")
    elif not re.search(r"[^\W\d_]", title):
        errors.append("The job title must contain letters.")
    elif len(title) > MAX_TITLE:
        errors.append(f"The job title is longer than {MAX_TITLE} characters; paste the description into its own field.")
    desc = (p.description or "").strip()
    if len(desc) > MAX_DESCRIPTION:
        errors.append(f"The description is longer than {MAX_DESCRIPTION:,} characters.")
    if errors:
        return errors, warnings

    text = html_to_text(plain_text_to_html(desc)) if desc else ""
    if not text:
        warnings.append("No description: the title-only text model is used (it is clearly weaker, "
                        "see the report). Paste the description for the full model.")
    elif len(text) < SHORT_DESCRIPTION:
        warnings.append(f"The description is very short ({len(text)} characters; the shortest one in our "
                        "data has 324). The prediction is less reliable.")
    if text:
        words = _WORD.findall(normalize(text))
        if sum(w in _DE_STOP or w in _EN_STOP for w in words) < 3:
            warnings.append("The description does not look German or English; the model only saw these two languages.")
    it, why = is_it(title, parse_tags(p.tags))
    if it:
        warnings.append(f"This looks like an IT posting ({why}). The model was trained on non-IT postings only.")
    if re.search(
        r"werkstudent|praktik|ausbildung|azubi|student|\bintern\b|internship|apprentice",
        title,
        re.IGNORECASE,
    ):
        warnings.append("Student jobs, internships and apprenticeships were excluded from the training data; "
                        "the model was not trained to judge them.")
    return errors, warnings


def to_frame(p: Posting) -> pd.DataFrame:
    """One row with the 22 structured features and the two text columns, built by the project's code."""
    posted = p.posted_at if p.posted_at is not None else pd.Timestamp.now(tz="UTC")
    posted = pd.Timestamp(posted)
    if posted.tzinfo is None:
        posted = posted.tz_localize(config.LOCAL_TZ)
    desc_html = plain_text_to_html((p.description or "").strip())
    raw = pd.DataFrame([{
        "id": "new-posting", "source": "arbeitnow", "title": (p.title or "").strip(),
        "company_name": (p.company or "").strip(), "location": (p.location or "").strip(),
        "tags": parse_tags(p.tags), "remote": bool(p.remote),
        "created_at": int(posted.tz_convert("UTC").timestamp()),
        "description_html": desc_html,
    }])
    feats = build_features(raw, include_source=False).reset_index(drop=True)
    feats["title"] = raw["title"].to_numpy()
    feats["description_text"] = [html_to_text(desc_html)]
    return feats


# ------------------------------------------------------------------- the bundle


def e5_available() -> bool:
    """Return True when PyTorch and sentence-transformers are both importable."""
    return (
        importlib.util.find_spec("torch") is not None
        and importlib.util.find_spec("sentence_transformers") is not None
    )


@contextmanager
def _torch_compat_unpickle():
    """Allow loading bundles whose metadata pickled ``torch.torch_version.TorchVersion`` without PyTorch."""
    orig = _joblib_np.NumpyUnpickler.find_class

    def compat_find_class(self, module, name):
        if module == "torch.torch_version" and name == "TorchVersion" and importlib.util.find_spec("torch") is None:
            return str
        return orig(self, module, name)

    _joblib_np.NumpyUnpickler.find_class = compat_find_class
    try:
        yield
    finally:
        _joblib_np.NumpyUnpickler.find_class = orig


def _uses_embedding_features(est) -> bool:
    """Return True if an estimator tree contains ``EmbeddingFeatures``."""
    est = _inner(est)
    if type(est).__name__ == "EmbeddingFeatures":
        return True
    for sub in getattr(est, "named_steps", {}).values():
        if _uses_embedding_features(sub):
            return True
    for sub in getattr(est, "named_estimators_", {}).values():
        if _uses_embedding_features(sub):
            return True
    for _, trans, _ in getattr(est, "transformers_", []) or getattr(est, "transformers", []):
        if trans not in ("drop", "passthrough") and _uses_embedding_features(trans):
            return True
    return False


def load_bundle(path: Path = BUNDLE_PATH) -> dict:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Download it with `python -m src.download_model` "
            "or train it locally with `python -m src.train_final`."
        )
    with _torch_compat_unpickle():
        bundle = joblib.load(path)
    if bundle.get("format") != 1:
        raise ValueError("unknown model bundle format")
    if not e5_available():
        required = {bundle.get("final"), bundle.get("no_description")}
        filtered = {}
        for name, entry in bundle.get("models", {}).items():
            if _uses_embedding_features(entry["estimator"]):
                if name in required:
                    raise RuntimeError(
                        f"Required model {name!r} needs PyTorch and sentence-transformers. "
                        "Install requirements-app.txt or select a non-embedding model."
                    )
                continue
            filtered[name] = entry
        bundle["models"] = filtered
    return bundle


def _inner(est):
    """The fitted pipeline inside a TunedThresholdClassifierCV (or the estimator itself)."""
    return getattr(est, "estimator_", est)


def _find_tfidf_lr(est):
    """The fitted TF-IDF + LogisticRegression pipeline inside a model, if there is one."""
    est = _inner(est)
    if hasattr(est, "named_steps") and "text" in est.named_steps:
        return est
    for sub in getattr(est, "named_estimators_", {}).values():
        found = _find_tfidf_lr(sub)
        if found is not None:
            return found
    return None


def word_contributions(est, row: pd.DataFrame, top: int = 8, letters: bool = False) -> dict:
    """Words of this posting that push the TF-IDF model towards each class.

    contribution = TF-IDF value of the term in this posting x its logistic-regression weight.
    Character groups of the title ("letters") are left out unless letters=True: they are part of
    the model but hard to read.
    """
    pipe = _find_tfidf_lr(est)
    if pipe is None:
        return {}
    Xt = pipe[:-1].transform(row)
    names = pipe.named_steps["text"].get_feature_names_out()
    coef = pipe.named_steps["model"].coef_[0]
    Xt = Xt.tocsr()
    idx = Xt.indices
    contrib = Xt.data * coef[idx]
    terms = []
    for i, c in zip(idx, contrib):
        block, term = names[i].split("__", 1)
        kind = {"title_words": "title word", "title_chars": "title letters", "desc_words": "description word"}[block]
        if block == "title_chars" and not letters:
            continue
        terms.append((term, kind, float(c)))
    order = sorted(terms, key=lambda t: t[2])
    to_entry = [t for t in reversed(order) if t[2] > 0][:top]
    to_exp = [t for t in order if t[2] < 0][:top]
    return {"towards entry-level": to_entry, "towards experienced": to_exp}


def component_probabilities(est, row: pd.DataFrame) -> dict:
    """For a stacked model: the probability of entry-level given by each part and the weights of the meta model."""
    inner = _inner(est)
    if not hasattr(inner, "named_estimators_"):
        return {}
    out = {name: float(sub.predict_proba(row)[0, 1]) for name, sub in inner.named_estimators_.items()}
    meta = inner.final_estimator_
    # with predict_proba stacking on a binary task, each base model gives one column: P(entry-level)
    weights = dict(zip(inner.named_estimators_.keys(), meta.coef_[0][-len(out):].tolist()))
    return {"parts": out, "meta_weights": weights, "meta_intercept": float(meta.intercept_[0])}


def predict(bundle: dict, p: Posting) -> dict:
    """Validate, build the features, predict with the saved model. Returns a JSON-friendly dict."""
    errors, warnings = validate(p)
    if errors:
        return {"ok": False, "errors": errors, "warnings": warnings}
    row = to_frame(p)
    has_description = bool(row.loc[0, "description_text"])
    name = bundle["final"] if has_description else bundle["no_description"]
    entry = bundle["models"][name]
    est, thr = entry["estimator"], float(entry["threshold"])
    t0 = time.time()
    prob = float(est.predict_proba(row)[0, 1])
    is_entry = int(est.predict(row)[0]) == 1          # the saved model's own rule: P(entry) vs its threshold
    seconds = time.time() - t0
    others = {}
    for other, e in bundle["models"].items():
        if other == name or (e["inputs"] == "all" and not has_description):
            continue
        q = float(e["estimator"].predict_proba(row)[0, 1])
        others[other] = {"probability": q, "threshold": float(e["threshold"]),
                         "label": "entry-level" if int(e["estimator"].predict(row)[0]) == 1 else "experienced"}
    shown = ["title_junior", "title_senior", "title_manager", "title_assistant", "years_min", "n_entry_cues",
             "n_senior_cues", "n_degree_cues", "desc_lang_de", "desc_n_chars", "city", "primary_tag", "company"]
    feats = {k: (None if pd.isna(v) else (v.item() if hasattr(v, "item") else v)) for k, v in row.loc[0, shown].items()}

    # explanations: from the model used if it has a text / stacked part, otherwise from the first saved
    # comparison model that has one (so the app can always show what the text says)
    usable = [name] + sorted(
        others,
        key=lambda o: bundle["models"][o]["inputs"] != ("all" if has_description else "title"),
    )
    words_from = next((n for n in usable if _find_tfidf_lr(bundle["models"][n]["estimator"]) is not None), None)
    comp_from = next(
        (n for n in usable if hasattr(_inner(bundle["models"][n]["estimator"]), "named_estimators_")),
        None,
    )
    return {
        "ok": True, "warnings": warnings,
        "label": "entry-level" if is_entry else "experienced",
        "probability_entry": prob, "threshold": thr, "model": name, "model_description": entry["description"],
        "seconds": round(seconds, 3),
        "components": component_probabilities(bundle["models"][comp_from]["estimator"], row) if comp_from else {},
        "components_model": comp_from,
        "words": word_contributions(bundle["models"][words_from]["estimator"], row) if words_from else {},
        "words_model": words_from,
        "features": feats, "other_models": others,
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Predict the experience level of one job posting.")
    ap.add_argument("--title", required=True)
    ap.add_argument("--description", default="")
    ap.add_argument("--description-file", type=Path)
    ap.add_argument("--company", default="")
    ap.add_argument("--location", default="")
    ap.add_argument("--tags", default="", help="comma-separated")
    ap.add_argument("--remote", action="store_true")
    ap.add_argument("--posted-at", default=None,
                    help="publication time, e.g. 2026-11-04T17:00 (Berlin time); default: now. Two features "
                         "(weekday and hour) depend on it")
    ap.add_argument("--bundle", type=Path, default=BUNDLE_PATH)
    args = ap.parse_args(argv)
    desc = args.description_file.read_text(encoding="utf-8") if args.description_file else args.description
    posted = pd.Timestamp(args.posted_at) if args.posted_at else None
    res = predict(load_bundle(args.bundle), Posting(args.title, desc, args.company, args.location,
                                                    parse_tags(args.tags), args.remote, posted))
    print(
        json.dumps(
            res,
            indent=2,
            ensure_ascii=False,
            default=lambda o: o.item() if isinstance(o, np.generic) else str(o),
        )
    )
    return 0 if res["ok"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
