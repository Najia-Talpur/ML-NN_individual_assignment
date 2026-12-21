"""Run the complete project: cleaning -> EDA -> RF & XGBoost on two stratified splits ->
calibration + threshold study -> figures, tables, saved models, QA checks.

Usage:  python src/runproject.py --data data/MLNN_assignment_data_2026A.xlsx --out outputs
"""
import argparse
import json
import platform
import sys
import time
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import sklearn
import xgboost
from sklearn.calibration import calibration_curve
from sklearn.inspection import permutation_importance
from sklearn.metrics import (ConfusionMatrixDisplay, average_precision_score, brier_score_loss,
                             precision_recall_curve, roc_auc_score, roc_curve)
from sklearn.model_selection import train_test_split

import eda
import evaluation as ev
import randomforest
import xgbmodel
from preprocessing import FEATURES, SEED, TARGET, load_and_clean

MODELS = {"Random Forest": randomforest, "XGBoost": xgbmodel}
SPLITS = {"70-30": 0.30, "80-20": 0.20}
COLORS = {"Random Forest": "#4C72B0", "XGBoost": "#DD8452"}
METHOD_COLORS = {"uncalibrated": "#7F7F7F", "sigmoid": "#2CA02C", "isotonic": "#9467BD"}


def save(fig, path):
    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


# ------------------------------------------------------------------ one experiment
def run_one(mod, split, test_size, df, out, n_boot, quick):
    name = mod.NAME
    tag = f"{name} {split}"
    t0 = time.time()
    X, y = df[FEATURES], df[TARGET]
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=test_size, stratify=y, random_state=SEED)
    print(f"\n=== {tag}: train {len(X_tr)} / test {len(X_te)} ===", flush=True)

    # 1) hyper-parameter search: stratified 5-fold CV on TRAINING data, ROC-AUC
    search = mod.tune(X_tr, y_tr, seed=SEED, n_iter=6 if quick else mod.N_ITER)
    best = search.best_estimator_
    bi = search.best_index_
    cvr = pd.DataFrame(search.cv_results_)
    cvr.sort_values("rank_test_score").head(10)[
        ["rank_test_score", "mean_train_score", "mean_test_score", "std_test_score", "params"]
    ].to_csv(out["tables"] / f"cv search top10 {name} {split}.csv", index=False)
    print(f"  best CV AUC {search.best_score_:.4f}; train AUC {cvr.loc[bi, 'mean_train_score']:.4f}")

    # 2) complexity / regularisation curve (training CV only)
    vals, tr_sc, va_sc = mod.complexity_curve(best, X_tr, y_tr, seed=SEED)

    # 3) calibration method chosen from training OOF probabilities only
    calib_tab, chosen, oof = ev.choose_calibration(best, X_tr, y_tr, SEED)
    calib_tab.insert(0, "model", name)
    calib_tab.insert(0, "split", split)
    print(f"  calibration chosen from training OOF Brier: {chosen}")

    # 4) thresholds chosen from training OOF probabilities of the chosen method
    sweep_oof = ev.threshold_sweep(y_tr, oof[chosen])
    thresholds = ev.select_thresholds(sweep_oof)
    assert len(oof[chosen]) == len(y_tr)  # thresholds can only see training rows

    # 5) final fits on the full training set, then ONE evaluation on the untouched test set
    final, p_te = {}, {}
    for m in ev.CALIBRATION_METHODS:
        final[m] = ev.fit_calibrated(best, X_tr, y_tr, m)
        p_te[m] = final[m].predict_proba(X_te)[:, 1]
    sweep_te = ev.threshold_sweep(y_te, p_te[chosen])  # diagnostic plot only; not used to choose anything

    prob_rows = []
    for m in ev.CALIBRATION_METHODS:
        pm = ev.probability_metrics(y_te, p_te[m], n_bins=5)
        a_lo, a_hi = ev.bootstrap_ci(y_te, p_te[m], ev.auc, n_boot, SEED)
        b_lo, b_hi = ev.bootstrap_ci(y_te, p_te[m], ev.brier, n_boot, SEED)
        prob_rows.append({"split": split, "model": name, "method": m,
                          "selected_by_train_oof": m == chosen, **pm,
                          "roc_auc_ci_low": a_lo, "roc_auc_ci_high": a_hi,
                          "brier_ci_low": b_lo, "brier_ci_high": b_hi})

    thr_rows = []
    for tname, t in thresholds.items():
        thr_rows.append({"split": split, "model": name, "calibration": chosen, "strategy": tname,
                         **ev.metrics_at_threshold(y_te, p_te[chosen], t)})

    conv_rows = []
    for variant, p in (("tuned, uncalibrated", p_te["uncalibrated"]), (f"selected on training OOF: {chosen}", p_te[chosen])):
        a_lo, a_hi = ev.bootstrap_ci(y_te, p, ev.auc, n_boot, SEED)
        conv_rows.append({
            "split": split, "model": name, "variant": variant,
            "cv_auc_validation_mean": float(cvr.loc[bi, "mean_test_score"]),
            "cv_auc_validation_std": float(cvr.loc[bi, "std_test_score"]),
            "cv_auc_train_mean": float(cvr.loc[bi, "mean_train_score"]),
            "test_roc_auc": float(roc_auc_score(y_te, p)), "test_auc_ci_low": a_lo, "test_auc_ci_high": a_hi,
            **{k: v for k, v in ev.metrics_at_threshold(y_te, p, 0.5).items() if k != "threshold"},
        })

    # 6) feature importance (native + permutation on test, descriptive only)
    imputer_names = list(best.named_steps["imputer"].get_feature_names_out(FEATURES))
    native = pd.DataFrame({"feature": imputer_names, "native_importance": mod.native_importance(best)})
    pi = permutation_importance(best, X_te, y_te, scoring="roc_auc", n_repeats=10 if quick else 30,
                                random_state=SEED, n_jobs=1)
    perm = pd.DataFrame({"feature": FEATURES, "permutation_importance_auc_drop": pi.importances_mean,
                         "permutation_std": pi.importances_std})
    imp = native.merge(perm, on="feature", how="outer")
    imp.insert(0, "model", name)
    imp.insert(0, "split", split)

    # 7) persist artefacts
    pd.DataFrame({"row_index": X_te.index, "y_true": y_te.values,
                  **{f"p_{m}": p_te[m] for m in ev.CALIBRATION_METHODS}}).to_csv(
        out["tables"] / f"test predictions {name} {split}.csv", index=False)
    sweep_oof.to_csv(out["tables"] / f"threshold sweep train OOF {name} {split}.csv", index=False)
    sweep_te.to_csv(out["tables"] / f"threshold sweep test diagnostic {name} {split}.csv", index=False)
    joblib.dump(best, out["models"] / f"{name} {split} tuned pipeline.joblib")
    joblib.dump(final[chosen], out["models"] / f"{name} {split} final {chosen} model.joblib")
    (out["models"] / f"{name} {split} best parameters.json").write_text(
        json.dumps({"best_params": {k: (None if v is None else (v.item() if hasattr(v, "item") else v))
                                    for k, v in search.best_params_.items()},
                    "best_cv_auc": float(search.best_score_), "seed": SEED, "chosen_calibration": chosen,
                    "thresholds_from_train_oof": thresholds}, indent=2), encoding="utf-8")
    print(f"  done in {time.time() - t0:.0f}s", flush=True)

    return dict(name=name, split=split, X_tr=X_tr, X_te=X_te, y_tr=y_tr, y_te=y_te, search=search, best=best,
                cvr=cvr, complexity=(vals, tr_sc, va_sc), calib_tab=calib_tab, chosen=chosen, oof=oof,
                thresholds=thresholds, sweep_oof=sweep_oof, sweep_te=sweep_te, final=final, p_te=p_te,
                prob_rows=prob_rows, thr_rows=thr_rows, conv_rows=conv_rows, imp=imp, mod=mod)


# ------------------------------------------------------------------ figures
def grid_keys():
    return [(s, m) for s in SPLITS for m in MODELS]


def fig_roc_pr(R, fig_dir):
    for kind in ("ROC", "PR"):
        fig, axes = plt.subplots(1, 2, figsize=(13, 5.6))
        for ax, split in zip(axes, SPLITS):
            for mname in MODELS:
                r = R[(split, mname)]
                p = r["p_te"][r["chosen"]]
                if kind == "ROC":
                    fpr, tpr, _ = roc_curve(r["y_te"], p)
                    ax.plot(fpr, tpr, color=COLORS[mname], lw=2,
                            label=f"{mname} (AUC {roc_auc_score(r['y_te'], p):.3f})")
                else:
                    prec, rec, _ = precision_recall_curve(r["y_te"], p)
                    ax.plot(rec, prec, color=COLORS[mname], lw=2,
                            label=f"{mname} (AP {average_precision_score(r['y_te'], p):.3f})")
            if kind == "ROC":
                ax.plot([0, 1], [0, 1], "--", color="grey", label="Chance")
                ax.set_xlabel("False positive rate (1 - specificity)"); ax.set_ylabel("True positive rate (sensitivity)")
            else:
                ax.set_xlabel("Recall (sensitivity)"); ax.set_ylabel("Precision")
                ax.axhline(r["y_te"].mean(), ls="--", color="grey", label=f"Prevalence {r['y_te'].mean():.2f}")
            ax.set_title(f"{'ROC' if kind == 'ROC' else 'Precision-recall'} curves, test set, {split} split")
            ax.legend(loc="lower right" if kind == "ROC" else "upper right")
        save(fig, fig_dir / ("Figure 07 ROC curves.png" if kind == "ROC" else "Figure 08 precision-recall curves.png"))


def fig_confusion(R, fig_dir):
    fig, axes = plt.subplots(2, 4, figsize=(17, 8))
    for i, split in enumerate(SPLITS):
        for j, mname in enumerate(MODELS):
            r = R[(split, mname)]
            p = r["p_te"][r["chosen"]]
            t_f1 = r["thresholds"]["F1-optimal (train OOF)"]
            for k, (t, lab) in enumerate(((0.5, "threshold 0.50"), (t_f1, f"F1-optimal threshold {t_f1:.2f}"))):
                ax = axes[i, 2 * j + k]
                cm = ev.confusion_matrix(r["y_te"], (p >= t).astype(int), labels=[0, 1])
                ConfusionMatrixDisplay(cm, display_labels=["Negative", "Positive"]).plot(
                    ax=ax, cmap="Blues", colorbar=False, values_format="d")
                ax.set_title(f"{mname}, {split}\n{lab}", fontsize=10)
    save(fig, fig_dir / "Figure 09 confusion matrices.png")


def fig_calibration(R, fig_dir):
    for which, fname, nb in (("test", "Figure 10 calibration curves test set.png", 6),
                             ("oof", "Figure 11 calibration curves training OOF.png", 10)):
        fig, axes = plt.subplots(2, 2, figsize=(13, 11))
        for ax, (split, mname) in zip(axes.ravel(), grid_keys()):
            r = R[(split, mname)]
            for m in ev.CALIBRATION_METHODS:
                if which == "test":
                    y_, p_ = r["y_te"], r["p_te"][m]
                else:
                    y_, p_ = r["y_tr"], r["oof"][m]
                frac, mean_p = calibration_curve(y_, p_, n_bins=nb, strategy="quantile")
                star = " *" if m == r["chosen"] else ""
                ax.plot(mean_p, frac, "o-", color=METHOD_COLORS[m], label=f"{m}{star}")
            ax.plot([0, 1], [0, 1], "--", color="grey", label="Perfect calibration")
            ax.set_xlim(0, 1); ax.set_ylim(0, 1)
            ax.set_xlabel("Mean predicted probability"); ax.set_ylabel("Observed positive fraction")
            ax.set_title(f"{mname}, {split} ({'test set' if which == 'test' else 'training, out-of-fold'})")
            ax.legend(title="* = chosen on training OOF Brier", fontsize=9)
        save(fig, fig_dir / fname)


def fig_threshold(R, fig_dir):
    cols = {"precision": "#4C72B0", "recall_sensitivity": "#C44E52", "f1": "#55A868", "balanced_accuracy": "#8172B3"}
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    for ax, key in zip(axes.ravel(), grid_keys()):
        r = R[key]
        s = r["sweep_te"]
        for c, col in cols.items():
            ax.plot(s["threshold"], s[c], color=col, label=c.replace("_", " "))
        ax.plot(r["sweep_oof"]["threshold"], r["sweep_oof"]["f1"], ":", color="#55A868", label="F1 (training OOF)")
        for (tn, t), ls in zip(r["thresholds"].items(), ["-", "--", "-.", ":", (0, (5, 1))]):
            if tn != "Default 0.50":
                ax.axvline(t, color="black", alpha=0.35, lw=1, ls=ls)
        ax.axvline(0.5, color="grey", lw=2, alpha=0.5)
        ax.set_ylim(0, 1.02); ax.set_xlabel("Probability threshold"); ax.set_ylabel("Metric value")
        ax.set_title(f"{key[1]}, {key[0]} ({r['chosen']} probabilities)")
        ax.legend(fontsize=8, loc="lower center", ncol=2)
    fig.suptitle("Threshold vs performance (test curves are diagnostic; vertical lines = thresholds chosen on training OOF)",
                 y=1.0, fontsize=11)
    save(fig, fig_dir / "Figure 12 threshold versus performance.png")

    fig, axes = plt.subplots(2, 2, figsize=(14, 9))
    for ax, key in zip(axes.ravel(), grid_keys()):
        r = R[key]; s = r["sweep_te"]
        ax.plot(s["threshold"], s["FP"], color="#DD8452", label="False positives")
        ax.plot(s["threshold"], s["FN"], color="#C44E52", label="False negatives")
        ax.axvline(0.5, color="grey", lw=2, alpha=0.5, label="Default 0.50")
        t = r["thresholds"]["F1-optimal (train OOF)"]
        ax.axvline(t, color="black", ls="--", label=f"F1-optimal {t:.2f}")
        ax.set_xlabel("Probability threshold"); ax.set_ylabel("Number of test patients")
        ax.set_title(f"{key[1]}, {key[0]}")
        ax.legend(fontsize=9)
    save(fig, fig_dir / "Figure 13 false positives and false negatives versus threshold.png")


def fig_importance(R, fig_dir):
    fig, axes = plt.subplots(2, 4, figsize=(21, 9))
    for j, key in enumerate(grid_keys()):
        r = R[key]; imp = r["imp"]
        nat = imp.dropna(subset=["native_importance"]).sort_values("native_importance")
        axes[0, j].barh(nat["feature"], nat["native_importance"], color=COLORS[key[1]])
        axes[0, j].set_title(f"{key[1]} {key[0]}: built-in importance", fontsize=10)
        per = imp.dropna(subset=["permutation_importance_auc_drop"]).sort_values("permutation_importance_auc_drop")
        axes[1, j].barh(per["feature"], per["permutation_importance_auc_drop"], xerr=per["permutation_std"],
                        color=COLORS[key[1]])
        axes[1, j].set_title(f"{key[1]} {key[0]}: permutation (AUC drop, test)", fontsize=10)
    save(fig, fig_dir / "Figure 14 feature importance.png")


def fig_complexity(R, fig_dir):
    fig, axes = plt.subplots(2, 2, figsize=(13, 10))
    for ax, key in zip(axes.ravel(), grid_keys()):
        vals, tr, va = R[key]["complexity"]
        for arr, lab, col in ((tr, "training CV folds", "#C44E52"), (va, "validation CV folds", "#4C72B0")):
            ax.plot(vals, arr.mean(1), "o-", color=col, label=lab)
            ax.fill_between(vals, arr.mean(1) - arr.std(1), arr.mean(1) + arr.std(1), color=col, alpha=0.15)
        ax.set_xlabel("max_depth"); ax.set_ylabel("ROC-AUC")
        ax.set_title(f"{key[1]}, {key[0]}: complexity curve (training CV only)")
        ax.legend()
    save(fig, fig_dir / "Figure 15 model complexity validation curves.png")


def fig_generalisation(R, conv, prob, fig_dir):
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.5))
    c = conv[conv.variant == "tuned, uncalibrated"].copy()
    c["label"] = c["model"] + "\n" + c["split"]
    x = np.arange(len(c)); w = 0.27
    axes[0].bar(x - w, c["cv_auc_train_mean"], w, label="CV training AUC", color="#C44E52")
    axes[0].bar(x, c["cv_auc_validation_mean"], w, yerr=c["cv_auc_validation_std"], label="CV validation AUC", color="#4C72B0")
    axes[0].bar(x + w, c["test_roc_auc"], w, label="Test AUC", color="#55A868")
    axes[0].set_xticks(x); axes[0].set_xticklabels(c["label"]); axes[0].set_ylim(0.6, 1.02)
    axes[0].set_ylabel("ROC-AUC"); axes[0].set_title("Generalisation: training vs validation vs test"); axes[0].legend()
    p = prob.copy(); p["label"] = p["model"] + "\n" + p["split"]
    labels = list(dict.fromkeys(p["label"]))
    w2 = 0.26
    for k, m in enumerate(ev.CALIBRATION_METHODS):
        sub = p[p.method == m].set_index("label").loc[labels]
        err = np.vstack([sub["brier"] - sub["brier_ci_low"], sub["brier_ci_high"] - sub["brier"]])
        axes[1].bar(np.arange(len(labels)) + (k - 1) * w2, sub["brier"], w2, yerr=err, label=m,
                    color=METHOD_COLORS[m], capsize=2)
    axes[1].set_xticks(np.arange(len(labels))); axes[1].set_xticklabels(labels)
    axes[1].set_ylabel("Brier score (lower is better)"); axes[1].set_title("Probability error on the test set (95% bootstrap CI)")
    axes[1].set_ylim(0.1, None); axes[1].legend()
    save(fig, fig_dir / "Figure 16 generalisation gap and Brier score.png")


# ------------------------------------------------------------------ QA
def qa_checks(R, df, out):
    rows = []

    def add(check, ok, detail):
        rows.append({"check": check, "status": "PASS" if ok else "FAIL", "detail": detail})

    for key, r in R.items():
        tag = f"{key[1]} {key[0]}"
        ov = set(r["X_tr"].index) & set(r["X_te"].index)
        add(f"{tag}: no train/test row overlap", len(ov) == 0, f"overlap={len(ov)}; train={len(r['X_tr'])}, test={len(r['X_te'])}")
        add(f"{tag}: stratified class balance", abs(r["y_tr"].mean() - r["y_te"].mean()) < 0.01,
            f"train positive {r['y_tr'].mean():.4f}, test positive {r['y_te'].mean():.4f}")
        imp = r["best"].named_steps["imputer"]
        med_train = r["X_tr"].median().values
        stats_ok = bool(np.allclose(imp.statistics_[:len(FEATURES)], med_train, equal_nan=True))
        add(f"{tag}: imputer fitted on training data only (medians = training medians)", stats_ok,
            f"imputer statistics equal training medians: {stats_ok}")
        add(f"{tag}: preprocessing inside Pipeline (re-fitted per CV fold)",
            [s for s, _ in r["best"].steps] == ["imputer", "model"], str([s for s, _ in r["best"].steps]))
        for m, p in r["p_te"].items():
            ok = bool(np.all((p >= 0) & (p <= 1)))
            pp = r["final"][m].predict_proba(r["X_te"])
            ok2 = np.allclose(pp.sum(axis=1), 1.0)
            add(f"{tag}: {m} probabilities valid", ok and ok2, f"min={p.min():.4f}, max={p.max():.4f}, rows sum to 1: {ok2}")
        manual = float(np.mean((r["p_te"][r["chosen"]] - r["y_te"].values) ** 2))
        add(f"{tag}: Brier recomputed by hand", np.isclose(manual, brier_score_loss(r["y_te"], r["p_te"][r["chosen"]])),
            f"manual={manual:.6f}")
        add(f"{tag}: thresholds chosen from training OOF only",
            len(r["oof"][r["chosen"]]) == len(r["y_tr"]) and len(r["sweep_oof"]) == len(ev.THRESHOLD_GRID),
            "; ".join(f"{k}={v:.2f}" for k, v in r["thresholds"].items()))
        # reproducibility: refit with the stored parameters and compare test probabilities
        again = r["mod"].build_pipeline(SEED).set_params(**r["search"].best_params_).fit(r["X_tr"], r["y_tr"])
        same = np.allclose(again.predict_proba(r["X_te"])[:, 1], r["p_te"]["uncalibrated"], atol=1e-12)
        add(f"{tag}: reproducible refit gives identical test probabilities", bool(same), "atol=1e-12")
        # figure/table consistency: recompute from the saved prediction file
        saved = pd.read_csv(out["tables"] / f"test predictions {key[1]} {key[0]}.csv")
        auc_saved = roc_auc_score(saved["y_true"], saved[f"p_{r['chosen']}"])
        auc_mem = roc_auc_score(r["y_te"], r["p_te"][r["chosen"]])
        add(f"{tag}: saved predictions reproduce reported AUC", np.isclose(auc_saved, auc_mem), f"{auc_saved:.6f}")
    # target encoding
    chk = pd.read_csv(out["data"] / "target label mapping check.csv")
    cols = [c for c in chk.columns if c != chk.columns[0]]
    single = ((chk[cols] > 0).sum(axis=1) == 1).all()
    add("target encoding: every raw label maps to exactly one class", bool(single), f"{len(chk)} distinct label spellings")
    add("target encoding: values are {0,1}", set(df[TARGET].unique()) == {0, 1}, str(sorted(df[TARGET].unique())))
    add("no duplicate rows remain", not df.duplicated(subset=FEATURES + [TARGET]).any(), f"rows={len(df)}")
    qa = pd.DataFrame(rows)
    qa.to_csv(out["logs"] / "QA checks.csv", index=False)
    return qa


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/MLNN_assignment_data_2026A.xlsx")
    ap.add_argument("--out", default="outputs")
    ap.add_argument("--quick", action="store_true", help="tiny search/bootstrap for smoke tests only")
    a = ap.parse_args()
    t_start = time.time()
    root = Path(a.out)
    out = {k: root / k for k in ("data", "figures", "tables", "models", "logs")}
    for p in out.values():
        p.mkdir(parents=True, exist_ok=True)
    n_boot = 100 if a.quick else 1000

    df, clog, info = load_and_clean(a.data, out["data"])
    eda.run_eda(df, out["figures"], out["tables"])

    R = {}
    for split, ts in SPLITS.items():
        for mname, mod in MODELS.items():
            R[(split, mname)] = run_one(mod, split, ts, df, out, n_boot, a.quick)

    conv = pd.DataFrame([x for r in R.values() for x in r["conv_rows"]])
    prob = pd.DataFrame([x for r in R.values() for x in r["prob_rows"]])
    thr = pd.DataFrame([x for r in R.values() for x in r["thr_rows"]])
    calib = pd.concat([r["calib_tab"] for r in R.values()], ignore_index=True)
    imp = pd.concat([r["imp"] for r in R.values()], ignore_index=True)
    params = pd.DataFrame([{"split": r["split"], "model": r["name"], "best_cv_auc": r["search"].best_score_,
                            **{k.replace("model__", ""): v for k, v in r["search"].best_params_.items()}}
                           for r in R.values()])

    # paired RF - XGB comparison on identical test rows
    paired = []
    for split in SPLITS:
        a_, b_ = R[(split, "Random Forest")], R[(split, "XGBoost")]
        for lab, fn in (("ROC-AUC", ev.auc), ("Brier", ev.brier)):
            d, lo, hi = ev.paired_bootstrap_diff(a_["y_te"], a_["p_te"][a_["chosen"]], b_["p_te"][b_["chosen"]], fn, n_boot, SEED)
            paired.append({"split": split, "metric": lab, "RF_minus_XGB": d, "ci_low": lo, "ci_high": hi,
                           "ci_excludes_zero": not (lo <= 0 <= hi)})
    paired = pd.DataFrame(paired)

    # sensitivity to training proportion
    key_metrics = ["test_roc_auc", "accuracy", "precision", "recall_sensitivity", "f1", "balanced_accuracy"]
    cal_variant = conv[conv.variant != "tuned, uncalibrated"]
    sens = cal_variant.pivot(index="model", columns="split", values=key_metrics)
    sens.columns = [f"{m} ({s})" for m, s in sens.columns]
    sens = sens.reset_index()

    conv.to_csv(out["tables"] / "Table 02 conventional performance.csv", index=False)
    prob.to_csv(out["tables"] / "Table 03 probability quality test set.csv", index=False)
    calib.to_csv(out["tables"] / "Table 03b calibration selection training OOF.csv", index=False)
    thr.to_csv(out["tables"] / "Table 04 threshold strategies test set.csv", index=False)
    paired.to_csv(out["tables"] / "Table 05 paired RF versus XGBoost.csv", index=False)
    sens.to_csv(out["tables"] / "Table 06 sensitivity to split proportion.csv", index=False)
    imp.to_csv(out["tables"] / "Table 07 feature importance.csv", index=False)
    params.to_csv(out["tables"] / "Table 01 best hyperparameters.csv", index=False)

    fig_roc_pr(R, out["figures"]); fig_confusion(R, out["figures"]); fig_calibration(R, out["figures"])
    fig_threshold(R, out["figures"]); fig_importance(R, out["figures"]); fig_complexity(R, out["figures"])
    fig_generalisation(R, conv, prob, out["figures"])

    qa = qa_checks(R, df, out)
    env = {"python": sys.version, "platform": platform.platform(), "numpy": np.__version__, "pandas": pd.__version__,
           "scikit-learn": sklearn.__version__, "xgboost": xgboost.__version__, "seed": SEED,
           "splits": SPLITS, "quick_mode": a.quick, "bootstrap_resamples": n_boot,
           "runtime_seconds": round(time.time() - t_start, 1), "dataset": info}
    (out["logs"] / "environment and run record.json").write_text(json.dumps(env, indent=2), encoding="utf-8")

    pd.set_option("display.width", 200)
    print("\n================ SUMMARY ================")
    print(conv[["split", "model", "variant", "test_roc_auc", "accuracy", "precision", "recall_sensitivity", "f1"]].round(3).to_string(index=False))
    print(prob[["split", "model", "method", "selected_by_train_oof", "brier", "ece", "roc_auc"]].round(4).to_string(index=False))
    print(qa["status"].value_counts().to_string())
    if (qa["status"] == "FAIL").any():
        print(qa[qa.status == "FAIL"].to_string()); sys.exit(1)
    print(f"Finished in {time.time() - t_start:.0f}s. Outputs in {root.resolve()}")


if __name__ == "__main__":
    main()
