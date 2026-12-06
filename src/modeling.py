"""Models of the Final stage, shared by the Final notebook, the training script and the app.

Everything here is a scikit-learn Pipeline, so every learned step (scaling, one-hot
encoding, the TF-IDF vocabulary and idf weights, the classifier, the stacking
weights and the decision threshold) is fitted on the training part of a fold only.

- make_preprocessor / make_structured_rf: the Endterm recipe and the Endterm model,
  unchanged (22 structured features, RandomForest with class weights).
- make_tfidf_lr: our own simple text model (TF-IDF + LogisticRegression).
- make_embedding_lr: frozen pretrained multilingual-e5 sentence embeddings + LogisticRegression.
- make_stack: structured model and text model(s) combined by stacking.
- tuned_threshold: wraps any model so that its decision threshold is chosen by
  5-fold cross-validation inside the training data (Endterm feedback).
"""

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier, StackingClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, TunedThresholdClassifierCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from src import config
from src.text_prep import clean_texts

RANDOM_STATE = 42
SPLIT_FINGERPRINT = "85950702b96fa7e63ad898071d5f1806fba680bc9ab0c8fd4fb7ed6d0beb5e2d"  # Midterm split.csv
TEXT_COLUMNS = ["title", "description_text"]

_FEATURE_INFO = json.loads(Path(config.FEATURE_COLUMNS_JSON).read_text(encoding="utf-8"))
FEATURES = [f["name"] for f in _FEATURE_INFO]
GROUP_OF = {f["name"]: f["group"][0].upper() for f in _FEATURE_INFO}   # "A", "B" or "C"
TYPE_OF = {f["name"]: f["type"] for f in _FEATURE_INFO}


def folds(seed: int = RANDOM_STATE) -> StratifiedKFold:
    """The 5 folds of the Midterm and the Endterm (seed 42)."""
    return StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)


# ----------------------------------------------------------------------------- data

def fingerprint(df: pd.DataFrame, cols) -> str:
    """sha256 of the sorted rows of the given columns (independent of row order and line endings)."""
    lines = sorted(df[list(cols)].astype(str).agg(",".join, axis=1))
    return hashlib.sha256("\n".join(lines).encode("utf-8")).hexdigest()


def load_split_data(root: Path | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """jobs_main.csv joined with the saved split.csv -> (train, test). Checks the Midterm fingerprint."""
    data_dir = (Path(root) / "data" / "processed") if root else Path(config.PROCESSED_DIR)
    jobs = pd.read_csv(data_dir / "jobs_main.csv", encoding="utf-8")
    split = pd.read_csv(data_dir / "split.csv", encoding="utf-8")
    if fingerprint(split, ["id", "split"]) != SPLIT_FINGERPRINT:
        raise RuntimeError("split.csv differs from the saved Midterm split")
    data = jobs.merge(split, on="id", how="left", validate="one_to_one")
    if data["split"].isna().any():
        raise RuntimeError("every posting must have a split")
    train = data[data["split"] == "train"].reset_index(drop=True)
    test = data[data["split"] == "test"].reset_index(drop=True)
    return train, test


# ------------------------------------------------------------ structured (Endterm)

def make_preprocessor(groups: str = "ABC") -> ColumnTransformer:
    """The Midterm/Endterm ColumnTransformer, unchanged: log / num / bin / cat parts."""
    cols = [c for c in FEATURES if GROUP_OF[c] in groups.upper()]
    log_cols = [c for c in cols if c == "desc_n_chars"]
    num_cols = [c for c in cols if TYPE_OF[c] == "numeric" and c not in log_cols]
    bin_cols = [c for c in cols if TYPE_OF[c] == "binary"]
    cat_cols = [c for c in cols if TYPE_OF[c] == "categorical"]
    parts = []
    if log_cols:
        parts.append(("log", Pipeline([
            ("log1p", FunctionTransformer(np.log1p, feature_names_out="one-to-one")),
            ("scale", StandardScaler())]), log_cols))
    if num_cols:
        parts.append(("num", Pipeline([
            ("impute", SimpleImputer(strategy="median")),
            ("scale", StandardScaler())]), num_cols))
    if bin_cols:
        parts.append(("bin", Pipeline([
            ("impute", SimpleImputer(strategy="most_frequent")),
            ("keep", "passthrough")]), bin_cols))
    if cat_cols:
        parts.append(("cat", Pipeline([
            ("impute", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=10,
                                     sparse_output=False))]), cat_cols))
    return ColumnTransformer(parts, remainder="drop")


def make_structured_rf(seed: int = RANDOM_STATE, groups: str = "ABC") -> Pipeline:
    """The Endterm model (reports/chosen_model_endterm.json): 22 features, RandomForest, class weights.

    groups="AB" drops the description features (used only for postings without a description).
    """
    rf = RandomForestClassifier(n_estimators=300, max_depth=None, min_samples_leaf=1, max_features="sqrt",
                                class_weight="balanced", random_state=seed, n_jobs=1)
    return Pipeline([("prep", make_preprocessor(groups)), ("model", rf)])


# ------------------------------------------------------------------ text: TF-IDF

def clean_step() -> FunctionTransformer:
    """First step of every text model: keep title and description, mask contact details (src/text_prep.py)."""
    return FunctionTransformer(clean_texts)


def make_tfidf(title: bool = True, description: bool = True, title_chars: bool = True) -> ColumnTransformer:
    """TF-IDF features of the cleaned title and description (fitted on the training part only).

    - title words: unigrams and bigrams, kept if they occur in at least 2 training titles;
    - title character n-grams (3-5, inside word boundaries): catch German compounds and
      spelling variants ("Sachbearbeiter", "Sachbearbeiterin", "Junior-");
    - description words: unigrams and bigrams in at least 3 descriptions and in at most 90 %
      of them, at most 50 000 terms.
    Sublinear term frequency (1 + log tf) everywhere; each block is L2-normalised.
    """
    parts = []
    if title:
        parts.append(("title_words", TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True), "title"))
        if title_chars:
            parts.append(("title_chars", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=3,
                                                         sublinear_tf=True), "title"))
    if description:
        parts.append(("desc_words", TfidfVectorizer(ngram_range=(1, 2), min_df=3, max_df=0.9, sublinear_tf=True,
                                                    max_features=50_000), "description_text"))
    return ColumnTransformer(parts, remainder="drop")


def make_tfidf_lr(title: bool = True, description: bool = True, C: float = 10.0) -> Pipeline:
    """Our own simple text model: TF-IDF + LogisticRegression with class weights."""
    return Pipeline([("clean", clean_step()),
                     ("text", make_tfidf(title, description)),
                     ("model", LogisticRegression(C=C, class_weight="balanced", max_iter=5000))])


# ----------------------------------------------------- text: pretrained embeddings

def make_embedding_lr(parts=("title", "description"), C: float = 1.0, cache_path=None) -> Pipeline:
    """Frozen multilingual-e5 sentence embeddings + LogisticRegression with class weights.

    The encoder is pretrained and is NOT fitted on our data; only the scaler and the
    logistic regression are fitted, on the training part of each fold.
    """
    from src.text_embed import EmbeddingFeatures  # torch is imported only when texts must be encoded
    return Pipeline([("clean", clean_step()),
                     ("embed", EmbeddingFeatures(parts=tuple(parts), cache_path=cache_path)),
                     ("scale", StandardScaler()),
                     ("model", LogisticRegression(C=C, class_weight="balanced", max_iter=5000))])


# ----------------------------------------------------------------- combinations

def make_stack(text_models: dict, structured: Pipeline | None = None, seed: int = RANDOM_STATE) -> StackingClassifier:
    """Stacking: the structured RandomForest and the text model(s) each give a probability of
    entry-level; a LogisticRegression learns how to weigh them.

    The probabilities used to fit the weighing model are out-of-fold predictions from 5 folds of
    the training part (StackingClassifier, cv=5), so the meta model never sees a probability
    that a base model produced for a row it was trained on.
    """
    estimators = [("structured", structured if structured is not None else make_structured_rf(seed))]
    estimators += list(text_models.items())
    return StackingClassifier(estimators, final_estimator=LogisticRegression(max_iter=5000),
                              cv=folds(seed), stack_method="predict_proba", n_jobs=1)


def tuned_threshold(model, seed: int = RANDOM_STATE) -> TunedThresholdClassifierCV:
    """Choose the decision threshold that maximises macro-F1 on 5 inner folds of the training data.

    The model is then refitted on all of its training data and the chosen threshold is kept
    (attribute best_threshold_). Validation and test rows are never used to pick it.
    """
    return TunedThresholdClassifierCV(model, scoring="f1_macro", cv=folds(seed), thresholds=THRESHOLD_GRID,
                                      refit=True, store_cv_results=True, random_state=seed)


THRESHOLD_GRID = np.round(np.arange(0.02, 0.99, 0.01), 2)  # candidate thresholds on P(entry-level)


def all_columns() -> list[str]:
    """Input columns of the Final models: the 22 structured features and the two text columns."""
    return FEATURES + TEXT_COLUMNS


# --------------------------------------------------------------- the candidates
# One registry for the notebook, src/train_final.py and the app, so a name always means the same model.
# inputs: "all" = structured features + title + description; "title" = no description needed.

def candidates(seed: int = RANDOM_STATE) -> dict:
    """name -> {"make": () -> unfitted model, "tuned": threshold chosen on training folds?, "inputs", "description"}."""
    tfidf = lambda: make_tfidf_lr(C=10)                       # noqa: E731
    e5 = lambda: make_embedding_lr(C=E5_C)                     # noqa: E731
    return {
        "RF structured (Endterm, threshold 0.5)": {
            "make": lambda: make_structured_rf(seed), "tuned": False, "inputs": "all", "kind": "structured",
            "description": "Endterm model: 22 hand-made features, RandomForest with class weights, threshold 0.5"},
        "RF structured": {
            "make": lambda: make_structured_rf(seed), "tuned": True, "inputs": "all", "kind": "structured",
            "description": "Endterm model with a threshold chosen on the training folds"},
        "TF-IDF + LR": {
            "make": tfidf, "tuned": True, "inputs": "all", "kind": "text",
            "description": "our own text model: TF-IDF of title and description + logistic regression"},
        "e5 + LR": {
            "make": e5, "tuned": True, "inputs": "all", "kind": "text",
            "description": "pretrained multilingual-e5-small embeddings of title and description + logistic regression",
        },
        "Stack: RF + TF-IDF": {
            "make": lambda: make_stack({"tfidf": tfidf()}, seed=seed), "tuned": True, "inputs": "all",
            "kind": "combined", "description": "structured RandomForest and TF-IDF text model, combined by stacking"},
        "Stack: RF + e5": {
            "make": lambda: make_stack({"e5": e5()}, seed=seed), "tuned": True, "inputs": "all",
            "kind": "combined", "description": "structured RandomForest and e5 text model, combined by stacking"},
        "Stack: RF + TF-IDF + e5": {
            "make": lambda: make_stack({"tfidf": tfidf(), "e5": e5()}, seed=seed), "tuned": True, "inputs": "all",
            "kind": "combined",
            "description": "structured RandomForest, TF-IDF and e5 text models, combined by stacking",
        },
    }


def no_description_candidates(seed: int = RANDOM_STATE) -> dict:
    """Models that need only the title and the metadata (for postings without a description)."""
    return {
        "TF-IDF + LR (title only)": {
            "make": lambda: make_tfidf_lr(description=False, C=10), "tuned": True, "inputs": "title", "kind": "text",
            "description": "TF-IDF of the title + logistic regression"},
        "e5 + LR (title only)": {
            "make": lambda: make_embedding_lr(parts=("title",), C=E5_C), "tuned": True, "inputs": "title",
            "kind": "text", "description": "pretrained e5 embedding of the title + logistic regression"},
        "RF metadata + title features": {
            "make": lambda: make_structured_rf(seed, groups="AB"), "tuned": True, "inputs": "title",
            "kind": "structured", "description": "RandomForest on the 14 metadata and title features"},
        "Stack: RF (no description) + TF-IDF title": {
            "make": lambda: make_stack({"tfidf": make_tfidf_lr(description=False, C=10)},
                                       structured=make_structured_rf(seed, groups="AB"), seed=seed),
            "tuned": True, "inputs": "title", "kind": "combined",
            "description": "RandomForest on metadata and title features + TF-IDF of the title, stacked"},
    }


# Inverse regularisation of LogisticRegression on e5 embeddings (chosen in Final notebook, section 4)
E5_C = 0.03


def build(spec: dict):
    """Unfitted model of a registry entry, wrapped in the threshold search when spec['tuned']."""
    model = spec["make"]()
    return tuned_threshold(model) if spec["tuned"] else model
