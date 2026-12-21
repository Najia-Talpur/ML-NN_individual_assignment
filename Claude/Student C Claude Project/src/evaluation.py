"""Evaluation and calibration module.

Rules enforced here:
  * calibration method and decision thresholds are chosen ONLY from out-of-fold (OOF)
    predictions on the TRAINING set;
  * the test set is used once, to report the already-fixed choices.
"""
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import (accuracy_score, average_precision_score, balanced_accuracy_score,
                             brier_score_loss, confusion_matrix, f1_score, log_loss,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import StratifiedKFold, cross_val_predict

THRESHOLD_GRID = np.round(np.arange(0.05, 0.951, 0.01), 2)
CALIBRATION_METHODS = ["uncalibrated", "sigmoid", "isotonic"]


# ---------------------------------------------------------------- probability quality
def expected_calibration_error(y, p, n_bins=10):
    """Equal-frequency ECE: weighted mean |observed rate - mean predicted probability|."""
    y, p = np.asarray(y), np.asarray(p)
    order = np.argsort(p, kind="mergesort")
    bins = np.array_split(order, n_bins)
    ece = 0.0
    for b in bins:
        if len(b):
            ece += len(b) / len(y) * abs(y[b].mean() - p[b].mean())
    return float(ece)


def probability_metrics(y, p, n_bins=10):
    p = np.clip(np.asarray(p, dtype=float), 1e-6, 1 - 1e-6)
    return {
        "roc_auc": float(roc_auc_score(y, p)),
        "pr_auc_average_precision": float(average_precision_score(y, p)),
        "brier": float(brier_score_loss(y, p)),
        "log_loss": float(log_loss(y, p)),
        "ece": expected_calibration_error(y, p, n_bins),
    }


# ---------------------------------------------------------------- calibration selection
def oof_probabilities(estimator, X, y, method, seed, n_splits=5):
    """Out-of-fold probabilities on the training set; calibration (if any) is fitted
    inside each outer fold on that fold's training part only."""
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed + 1)
    est = clone(estimator)
    if method != "uncalibrated":
        est = CalibratedClassifierCV(est, method=method, cv=5)
    return cross_val_predict(est, X, y, cv=cv, method="predict_proba", n_jobs=1)[:, 1]


def choose_calibration(estimator, X_train, y_train, seed):
    """Compare uncalibrated / sigmoid / isotonic by OOF Brier score on training data."""
    rows, oof = [], {}
    for m in CALIBRATION_METHODS:
        p = oof_probabilities(estimator, X_train, y_train, m, seed)
        oof[m] = p
        rows.append({"method": m, **probability_metrics(y_train, p, n_bins=10)})
    table = pd.DataFrame(rows)
    chosen = table.sort_values("brier").iloc[0]["method"]
    table["selected_by_oof_brier"] = table["method"].eq(chosen)
    return table, chosen, oof


def fit_calibrated(estimator, X_train, y_train, method):
    est = clone(estimator)
    if method == "uncalibrated":
        return est.fit(X_train, y_train)
    return CalibratedClassifierCV(est, method=method, cv=5).fit(X_train, y_train)


# ---------------------------------------------------------------- thresholds
def metrics_at_threshold(y, p, t):
    y = np.asarray(y)
    pred = (np.asarray(p) >= t).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {
        "threshold": float(t),
        "accuracy": float(accuracy_score(y, pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
        "precision": float(precision_score(y, pred, zero_division=0)),
        "recall_sensitivity": float(recall_score(y, pred, zero_division=0)),
        "specificity": float(tn / (tn + fp)) if (tn + fp) else float("nan"),
        "f1": float(f1_score(y, pred, zero_division=0)),
        "TN": int(tn), "FP": int(fp), "FN": int(fn), "TP": int(tp),
    }


def threshold_sweep(y, p, grid=THRESHOLD_GRID):
    return pd.DataFrame([metrics_at_threshold(y, p, t) for t in grid])


def select_thresholds(sweep_oof, min_recall=0.80, fn_cost=2.0):
    """Choose thresholds from the TRAINING OOF sweep (never from test labels)."""
    s = sweep_oof.copy()
    s["dist_to_default"] = (s["threshold"] - 0.5).abs()
    s["cost"] = fn_cost * s["FN"] + s["FP"]

    def pick(col, ascending=False):
        best = s[col].min() if ascending else s[col].max()
        cand = s[np.isclose(s[col], best)]
        return float(cand.sort_values("dist_to_default").iloc[0]["threshold"])

    feasible = s[s["recall_sensitivity"] >= min_recall]
    t_recall = float(feasible["threshold"].max()) if len(feasible) else float(s["threshold"].min())
    return {
        "Default 0.50": 0.50,
        "F1-optimal (train OOF)": pick("f1"),
        "Balanced-accuracy-optimal (train OOF)": pick("balanced_accuracy"),
        f"High sensitivity: recall >= {min_recall:.2f} (train OOF)": t_recall,
        f"Cost-weighted: FN = {fn_cost:g} x FP (train OOF)": pick("cost", ascending=True),
    }


# ---------------------------------------------------------------- uncertainty
def bootstrap_ci(y, p, fn, n_boot=1000, seed=0):
    rng = np.random.default_rng(seed)
    y, p = np.asarray(y), np.asarray(p)
    vals = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(y), len(y))
        if y[idx].min() == y[idx].max():
            continue
        vals.append(fn(y[idx], p[idx]))
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return float(lo), float(hi)


def paired_bootstrap_diff(y, p1, p2, fn, n_boot=1000, seed=0):
    """fn(y, p1) - fn(y, p2) with a 95% bootstrap interval (same resamples for both models)."""
    rng = np.random.default_rng(seed)
    y, p1, p2 = np.asarray(y), np.asarray(p1), np.asarray(p2)
    d = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(y), len(y))
        if y[idx].min() == y[idx].max():
            continue
        d.append(fn(y[idx], p1[idx]) - fn(y[idx], p2[idx]))
    lo, hi = np.percentile(d, [2.5, 97.5])
    return float(fn(y, p1) - fn(y, p2)), float(lo), float(hi)


def auc(y, p):
    return roc_auc_score(y, p)


def brier(y, p):
    return brier_score_loss(y, p)
