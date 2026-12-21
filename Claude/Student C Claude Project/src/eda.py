"""Exploratory data analysis figures (descriptive only; nothing here feeds model selection)."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from preprocessing import FEATURES, TARGET, RAW_TARGET, outlier_table

CLASS_LABEL = {0: "Negative (0)", 1: "Positive (1)"}
PALETTE = {"Negative (0)": "#4C72B0", "Positive (1)": "#C44E52"}


def _save(fig, path):
    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def run_eda(df, fig_dir, table_dir):
    fig_dir, table_dir = Path(fig_dir), Path(table_dir)
    sns.set_theme(style="whitegrid", context="notebook")
    d = df.copy()
    d["Class"] = d[TARGET].map(CLASS_LABEL)

    # Figure 1 - outcome class proportions (+ original label variants preserved)
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.6), gridspec_kw={"width_ratios": [1, 1.5]})
    counts = d[TARGET].value_counts().sort_index()
    bars = ax[0].bar([CLASS_LABEL[i] for i in counts.index], counts.values,
                     color=[PALETTE[CLASS_LABEL[i]] for i in counts.index])
    for b, v in zip(bars, counts.values):
        ax[0].text(b.get_x() + b.get_width() / 2, v + 5, f"{v}\n({100 * v / counts.sum():.1f}%)", ha="center")
    ax[0].set_ylabel("Number of patients")
    ax[0].set_title("Class proportions after standardising labels")
    ax[0].set_ylim(0, counts.max() * 1.2)
    raw = d.groupby([d[RAW_TARGET].str.strip().str.lower(), "Class"]).size().reset_index(name="n")
    order = raw.groupby(RAW_TARGET)["n"].sum().sort_values(ascending=False).index
    sns.barplot(data=raw, y=RAW_TARGET, x="n", hue="Class", order=order, palette=PALETTE, dodge=False, ax=ax[1])
    ax[1].set_xlabel("Rows")
    ax[1].set_ylabel("Original label text")
    ax[1].set_title("Original label variants and the class each maps to")
    ax[1].legend(title="Mapped class")
    _save(fig, fig_dir / "Figure 01 outcome class proportions.png")

    # Figure 2 - feature distributions by outcome
    fig, axes = plt.subplots(2, 4, figsize=(16, 7))
    for a, c in zip(axes.ravel(), FEATURES):
        sns.kdeplot(data=d, x=c, hue="Class", palette=PALETTE, common_norm=False, fill=True, alpha=0.3,
                    cut=0, ax=a, legend=(c == FEATURES[0]))
        a.set_title(c)
        a.set_xlabel("")
    fig.suptitle("Feature distributions by outcome (observed values only)", y=1.01)
    _save(fig, fig_dir / "Figure 02 feature distributions by outcome.png")

    # Figure 3 - correlation structure (Spearman, pairwise complete)
    corr = d[FEATURES + [TARGET]].corr(method="spearman")
    corr.round(3).to_csv(table_dir / "spearman correlation matrix.csv")
    fig, ax = plt.subplots(figsize=(9, 7.5))
    mask = np.triu(np.ones_like(corr, dtype=bool), k=1)
    sns.heatmap(corr, mask=mask, cmap="vlag", center=0, vmin=-1, vmax=1, annot=True, fmt=".2f", ax=ax,
                cbar_kws={"label": "Spearman rho"})
    ax.set_title("Correlation structure (Spearman, pairwise complete)")
    _save(fig, fig_dir / "Figure 03 correlation structure.png")

    # Figure 4 - outlier analysis
    out = outlier_table(d)
    out.to_csv(table_dir / "outlier summary IQR.csv", index=False)
    fig, axes = plt.subplots(2, 4, figsize=(16, 7))
    for a, c in zip(axes.ravel(), FEATURES):
        sns.boxplot(data=d, x="Class", y=c, hue="Class", palette=PALETTE, legend=False, ax=a, fliersize=3)
        n_out = int(out.loc[out.feature == c, "n_outliers"].iloc[0])
        a.set_title(f"{c}  ({n_out} IQR outliers)")
        a.set_xlabel("")
    fig.suptitle("Outlier analysis (Tukey 1.5 x IQR rule; outliers are reported, not removed)", y=1.01)
    _save(fig, fig_dir / "Figure 04 outlier analysis.png")

    # Figure 5 - feature relationships with the outcome
    rho = d[FEATURES].apply(lambda s: s.corr(d[TARGET], method="spearman")).sort_values()
    rho.round(3).rename("spearman_rho_with_outcome").to_csv(table_dir / "feature outcome association.csv")
    fig, ax = plt.subplots(1, 3, figsize=(17, 5))
    ax[0].barh(rho.index, rho.values, color=["#C44E52" if v > 0 else "#4C72B0" for v in rho.values])
    ax[0].set_xlabel("Spearman rho with outcome")
    ax[0].set_title("Association of each feature with outcome")
    sns.scatterplot(data=d, x="Glucose", y="BMI", hue="Class", palette=PALETTE, alpha=0.6, s=28, ax=ax[1])
    ax[1].set_title("Glucose vs BMI by outcome")
    g = d.dropna(subset=["Glucose"]).copy()
    g["Glucose band"] = pd.qcut(g["Glucose"], 5, duplicates="drop")
    rate = g.groupby("Glucose band", observed=True)[TARGET].mean() * 100
    ax[2].bar(range(len(rate)), rate.values, color="#55A868")
    ax[2].set_xticks(range(len(rate)))
    ax[2].set_xticklabels([f"{iv.left:.0f}-{iv.right:.0f}" for iv in rate.index], rotation=20)
    ax[2].set_xlabel("Glucose quintile (mg/dL)")
    ax[2].set_ylabel("Positive rate (%)")
    ax[2].set_title("Positive rate rises with glucose")
    _save(fig, fig_dir / "Figure 05 feature relationships with outcome.png")

    # Figure 6 - missingness (overall and by class)
    miss = d[FEATURES].isna().mean().mul(100)
    miss_cls = d.groupby("Class")[FEATURES].apply(lambda x: x.isna().mean() * 100).T
    pd.concat([miss.rename("missing_pct_overall"), miss_cls], axis=1).round(2).to_csv(
        table_dir / "missingness summary.csv")
    fig, ax = plt.subplots(figsize=(10, 4.8))
    miss_cls.plot.bar(ax=ax, color=[PALETTE[c] for c in miss_cls.columns], width=0.8)
    ax.set_ylabel("Missing values (%)")
    ax.set_title("Missingness after cleaning, by feature and class")
    ax.legend(title="Class")
    plt.setp(ax.get_xticklabels(), rotation=30, ha="right")
    _save(fig, fig_dir / "Figure 06 missingness by feature and class.png")

    # descriptive statistics
    desc = d[FEATURES].describe().T
    desc["missing"] = d[FEATURES].isna().sum()
    desc.round(3).to_csv(table_dir / "descriptive statistics.csv")
    return out
