"""Evaluation helpers of the Final notebook: one protocol for every model.

cv_evaluate() fits each model on the training part of each of the 5 folds and predicts the
held-out part, in parallel over (model, fold) pairs. For models wrapped in the threshold
search (src.modeling.tuned_threshold) the threshold is chosen inside the training part
only. It returns out-of-fold probabilities, the threshold used in each fold, and per-fold
metrics: macro-F1 (the project metric), PR-AUC for entry-level (average precision, asked
for in the Endterm feedback), F1 / precision / recall for entry-level, balanced accuracy.
"""

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.stats import binomtest
from sklearn.base import clone
from sklearn.metrics import (average_precision_score, balanced_accuracy_score, f1_score, precision_score,
                             recall_score, roc_auc_score)

from src.modeling import build

METRICS = ["f1_macro", "pr_auc_entry", "f1_entry", "precision_entry", "recall_entry", "balanced_accuracy"]


def metrics(y, proba, threshold, pred=None) -> dict:
    """All metrics for one set of predictions.

    `pred` are the model's own labels (model.predict); without them the label is entry-level
    when proba >= threshold (the rule of TunedThresholdClassifierCV).
    """
    y = np.asarray(y)
    pred = (np.asarray(proba) >= threshold).astype(int) if pred is None else np.asarray(pred).astype(int)
    return {"f1_macro": f1_score(y, pred, average="macro"),
            "pr_auc_entry": average_precision_score(y, proba),
            "f1_entry": f1_score(y, pred, pos_label=1, zero_division=0),
            "precision_entry": precision_score(y, pred, pos_label=1, zero_division=0),
            "recall_entry": recall_score(y, pred, pos_label=1, zero_division=0),
            "balanced_accuracy": balanced_accuracy_score(y, pred),
            "roc_auc": roc_auc_score(y, proba)}


def _fit_fold(name, spec, X, y, tr, va):
    model = build(spec)
    model.fit(X.iloc[tr], y.iloc[tr])
    proba = model.predict_proba(X.iloc[va])[:, 1]
    pred = model.predict(X.iloc[va])        # the model's own decision rule
    thr = float(model.best_threshold_) if spec["tuned"] else 0.5
    return name, va, proba, pred, thr


def cv_evaluate(specs: dict, X: pd.DataFrame, y: pd.Series, cv, groups=None, n_jobs: int = -1):
    """Cross-validate every registry entry in `specs` on the same folds.

    Returns a dict with "summary" (mean of each metric, fold SD of macro-F1 and PR-AUC,
    mean threshold), "folds" (macro-F1 per fold), "folds_ap" (PR-AUC per fold),
    "oof" (out-of-fold probability per row and model), "oof_pred" (out-of-fold labels),
    "thresholds" (per fold) and
    "per_fold" (all metrics per model and fold).
    """
    splits = list(cv.split(X, y, groups))
    jobs = [delayed(_fit_fold)(name, spec, X, y, tr, va) for name, spec in specs.items()
            for tr, va in splits]
    results = Parallel(n_jobs=n_jobs)(jobs)
    oof = pd.DataFrame(index=X.index, columns=list(specs), dtype=float)
    oof_pred = pd.DataFrame(index=X.index, columns=list(specs), dtype=float)
    thresholds = {name: [] for name in specs}
    rows = []
    for k, (name, va, proba, pred, thr) in enumerate(results):
        fold = k % len(splits)
        oof.iloc[va, oof.columns.get_loc(name)] = proba
        oof_pred.iloc[va, oof_pred.columns.get_loc(name)] = pred
        thresholds[name].append(thr)
        m = metrics(y.iloc[va], proba, thr, pred)
        rows.append({"model": name, "fold": f"fold {fold + 1}", "threshold": thr, **m})
    per_fold = pd.DataFrame(rows)
    summary = per_fold.groupby("model", sort=False)[METRICS + ["threshold"]].mean()
    summary["f1_macro_sd"] = per_fold.groupby("model", sort=False)["f1_macro"].std(ddof=1)
    summary["pr_auc_sd"] = per_fold.groupby("model", sort=False)["pr_auc_entry"].std(ddof=1)
    summary = summary.loc[list(specs)]
    folds = per_fold.pivot(index="model", columns="fold", values="f1_macro").loc[list(specs)]
    folds_ap = per_fold.pivot(index="model", columns="fold", values="pr_auc_entry").loc[list(specs)]
    return {"summary": summary, "folds": folds, "folds_ap": folds_ap, "oof": oof, "oof_pred": oof_pred,
            "thresholds": pd.DataFrame(thresholds, index=[f"fold {i + 1}" for i in range(len(splits))]).T,
            "per_fold": per_fold}


def gain(folds: pd.DataFrame, new: str, ref: str) -> dict:
    """The Endterm acceptance rule: mean gain >= one fold SD of the reference, in at least 4 of 5 folds."""
    d = folds.loc[new] - folds.loc[ref]
    sd_ref = folds.loc[ref].std(ddof=1)
    return {"comparison": f"{new}  vs  {ref}", "mean gain": d.mean(), "folds better": int((d > 0).sum()),
            "min": d.min(), "max": d.max(), "SD of the gains": d.std(ddof=1), "fold SD of reference": sd_ref,
            "accepted by the rule": bool(d.mean() >= sd_ref and (d > 0).sum() >= 4)}


def bootstrap(y, preds: dict, probas: dict, n: int = 2000, seed: int = 42) -> dict:
    """2000 bootstrap resamples of the test rows: {model: {"f1_macro": array, "pr_auc_entry": array}}."""
    rng = np.random.default_rng(seed)
    y = np.asarray(y)
    idx = rng.integers(0, len(y), size=(n, len(y)))
    out = {}
    for name in preds:
        p, q = np.asarray(preds[name]), np.asarray(probas[name])
        out[name] = {"f1_macro": np.array([f1_score(y[i], p[i], average="macro") for i in idx]),
                     "pr_auc_entry": np.array([average_precision_score(y[i], q[i]) for i in idx])}
    return out


def mcnemar(y, pred_a, pred_b) -> dict:
    """Exact McNemar test on the rows where exactly one of two models is right."""
    y = np.asarray(y)
    a_right, b_right = np.asarray(pred_a) == y, np.asarray(pred_b) == y
    only_a, only_b = int((a_right & ~b_right).sum()), int((~a_right & b_right).sum())
    p = binomtest(only_a, only_a + only_b, 0.5).pvalue if only_a + only_b else 1.0
    return {"only A right": only_a, "only B right": only_b, "p-value (exact)": p}


def refit_predict(specs: dict, X_train, y_train, X_test, n_jobs: int = -1) -> dict:
    """Fit each model on all training rows and predict the test rows: {name: (fitted, proba, threshold, labels)}."""
    def one(name, spec):
        model = build(spec).fit(X_train, y_train)
        thr = float(model.best_threshold_) if spec["tuned"] else 0.5
        return name, model, model.predict_proba(X_test)[:, 1], thr, model.predict(X_test)
    res = Parallel(n_jobs=n_jobs)(delayed(one)(n, s) for n, s in specs.items())
    return {name: (model, proba, thr, pred) for name, model, proba, thr, pred in res}


__all__ = ["METRICS", "metrics", "cv_evaluate", "gain", "bootstrap", "mcnemar", "refit_predict", "clone"]
