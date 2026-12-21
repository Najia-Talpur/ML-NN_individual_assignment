import argparse
import json
import re
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    brier_score_loss,
    roc_auc_score,
    confusion_matrix,
    ConfusionMatrixDisplay,
    classification_report
)
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline

from xgboost import XGBClassifier

warnings.filterwarnings("ignore")
sns.set_theme(style="white", context="talk")

MEASURES = [
    "Pregnancies",
    "Glucose",
    "BloodPressure",
    "SkinThickness",
    "Insulin",
    "BMI",
    "DiabetesPedigreeFunction",
    "Age"
]
OUTCOME_NAME = "Outcome"
ZERO_CODED = ("Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI")


def argument_bundle():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="MLNN_assignment_data_2026A(1).xlsx")
    parser.add_argument("--output", default="Learner_C_Calibration_Thresholds")
    return parser.parse_args()


def workbook_location(value):
    given = Path(value).expanduser()
    beside = Path(__file__).resolve().parent / value
    if given.exists():
        return given.resolve()
    if beside.exists():
        return beside.resolve()
    raise FileNotFoundError(f"Unable to open the Excel data file: {value}")


def parse_cell(raw_value):
    if pd.isna(raw_value):
        return np.nan
    text_value = str(raw_value).strip().lower().replace(",", ".")
    if text_value in {"", "?", "na", "n/a", "nan", "none", "null", "missing", "missing value"}:
        return np.nan
    match = re.search(r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)", text_value)
    return float(match.group(0)) if match else np.nan


def parse_class(raw_value):
    if pd.isna(raw_value):
        return np.nan
    normalized = str(raw_value).strip().lower()
    mapping = {"yes": 1, "true": 1, "positive": 1, "pos": 1, "no": 0, "false": 0, "negative": 0, "neg": 0}
    if normalized in mapping:
        return mapping[normalized]
    try:
        candidate = float(normalized)
        if candidate in (0, 1):
            return int(candidate)
    except ValueError:
        return np.nan
    return np.nan


def harvest_table(file_path, output_folder):
    raw_table = pd.read_excel(file_path, header=None, dtype=object)
    title_row = None
    for position in range(min(12, len(raw_table))):
        cells = [str(value).lower().strip() for value in raw_table.iloc[position].tolist()]
        if any("pregnan" in value for value in cells) and any("outcome" in value for value in cells):
            title_row = position
            break
    if title_row is None:
        raise ValueError("No recognisable header row was found.")

    headings = [str(value).strip() if not pd.isna(value) else "" for value in raw_table.iloc[title_row]]
    body = raw_table.iloc[title_row + 1:].copy()
    body.columns = headings
    body = body.dropna(how="all")

    canonical = {}
    for column in body.columns:
        key = re.sub(r"[^a-z]", "", str(column).lower())
        if "pregnan" in key:
            canonical["Pregnancies"] = column
        elif "glucose" in key:
            canonical["Glucose"] = column
        elif "bloodpressure" in key:
            canonical["BloodPressure"] = column
        elif "skinthickness" in key:
            canonical["SkinThickness"] = column
        elif "insulin" in key:
            canonical["Insulin"] = column
        elif key == "bmi":
            canonical["BMI"] = column
        elif "pedigree" in key:
            canonical["DiabetesPedigreeFunction"] = column
        elif key == "age":
            canonical["Age"] = column
        elif "outcome" in key or key == "target":
            canonical["Outcome"] = column

    absent = [field for field in MEASURES + [OUTCOME_NAME] if field not in canonical]
    if absent:
        raise ValueError(f"Required columns absent: {absent}")

    table = pd.DataFrame()
    for field in MEASURES:
        table[field] = body[canonical[field]].map(parse_cell)
    table[OUTCOME_NAME] = body[canonical[OUTCOME_NAME]].map(parse_class)
    table = table.dropna(subset=[OUTCOME_NAME]).copy()
    table[OUTCOME_NAME] = table[OUTCOME_NAME].astype(int)

    for field in ZERO_CODED:
        table.loc[table[field].eq(0), field] = np.nan
    for field in MEASURES:
        impossible = table[field].lt(0)
        if field == "Age":
            impossible = impossible | table[field].gt(120)
        table.loc[impossible, field] = np.nan

    table.reset_index(drop=True, inplace=True)
    output_folder.mkdir(parents=True, exist_ok=True)
    table.to_csv(output_folder / "C_model_input.csv", index=False)

    inventory = {
        "input_file": file_path.name,
        "records_used": int(table.shape[0]),
        "feature_names": MEASURES,
        "positive_fraction": float(table[OUTCOME_NAME].mean()),
        "missing_cells_per_feature": table[MEASURES].isna().sum().astype(int).to_dict(),
        "header_row": int(title_row)
    }
    (output_folder / "C_dataset_inventory.json").write_text(json.dumps(inventory, indent=2), encoding="utf-8")
    return table


def create_visual_summary(table, output_folder):
    destination = output_folder / "C_diagnostic_figures"
    destination.mkdir(exist_ok=True)

    fig, ax = plt.subplots(figsize=(7, 5))
    proportions = table[OUTCOME_NAME].value_counts(normalize=True).sort_index()
    ax.pie(proportions.values, labels=[f"Class {i}" for i in proportions.index], autopct="%1.1f%%", startangle=90)
    ax.set_title("Target composition")
    fig.tight_layout()
    fig.savefig(destination / "C01_target_composition.png", dpi=180)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 5))
    sns.violinplot(data=table, x=OUTCOME_NAME, y="Glucose", inner="quartile", cut=0, ax=ax)
    ax.set_title("Glucose distribution across target groups")
    ax.set_xlabel("Outcome")
    ax.set_ylabel("Glucose measurement")
    fig.tight_layout()
    fig.savefig(destination / "C02_glucose_by_group.png", dpi=180)
    plt.close(fig)

    corr = table[MEASURES + [OUTCOME_NAME]].corr()
    fig, ax = plt.subplots(figsize=(9, 7))
    sns.heatmap(corr, cmap="vlag", center=0, annot=True, fmt=".2f", ax=ax)
    ax.set_title("Association map of input variables")
    fig.tight_layout()
    fig.savefig(destination / "C03_association_map.png", dpi=180)
    plt.close(fig)


def classifier_candidates(y_values):
    ratio = (y_values == 0).sum() / max((y_values == 1).sum(), 1)
    rf_model = RandomForestClassifier(
        random_state=263,
        class_weight="balanced",
        n_jobs=-1
    )
    rf_options = {
        "estimator__n_estimators": [160, 240, 360, 480],
        "estimator__max_depth": [None, 3, 6, 10, 14],
        "estimator__min_samples_leaf": [1, 2, 4, 6],
        "estimator__max_samples": [None, 0.7, 0.85],
        "estimator__criterion": ["gini", "entropy", "log_loss"]
    }

    xgb_model = XGBClassifier(
        objective="binary:logistic",
        eval_metric="logloss",
        random_state=263,
        n_jobs=-1,
        tree_method="hist",
        scale_pos_weight=ratio
    )
    xgb_options = {
        "estimator__n_estimators": [140, 230, 340, 460],
        "estimator__max_depth": [2, 3, 4, 5],
        "estimator__learning_rate": [0.02, 0.04, 0.08, 0.14],
        "estimator__gamma": [0, 0.1, 0.3, 0.6],
        "estimator__subsample": [0.7, 0.82, 0.95],
        "estimator__colsample_bytree": [0.7, 0.82, 0.95],
        "estimator__reg_alpha": [0, 0.05, 0.2, 0.5]
    }
    return {"Forest": (rf_model, rf_options), "BoostedTrees": (xgb_model, xgb_options)}


def reliability_analysis(actual, scores, label, output_folder):
    observed, predicted = calibration_curve(actual, scores, n_bins=8, strategy="quantile")
    fig, ax = plt.subplots(figsize=(6.5, 6))
    ax.plot(predicted, observed, marker="o", linewidth=2, label=label)
    ax.plot([0, 1], [0, 1], linestyle="--", color="grey", label="Ideal calibration")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xlabel("Mean predicted probability")
    ax.set_ylabel("Observed positive fraction")
    ax.set_title(f"Reliability diagram: {label}")
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_folder / f"C_reliability_{label.lower().replace(' ', '_')}.png", dpi=180)
    plt.close(fig)


def threshold_diagnostics(actual, scores, label, output_folder):
    rows = []
    for cutoff in np.round(np.arange(0.25, 0.751, 0.05), 2):
        decision = (scores >= cutoff).astype(int)
        rows.append({
            "classifier": label,
            "probability_cutoff": float(cutoff),
            "accuracy": float(accuracy_score(actual, decision)),
            "balanced_accuracy": float(balanced_accuracy_score(actual, decision)),
            "precision": float(precision_score(actual, decision, zero_division=0)),
            "recall": float(recall_score(actual, decision, zero_division=0)),
            "f1": float(f1_score(actual, decision, zero_division=0))
        })
    curve = pd.DataFrame(rows)
    curve.to_csv(output_folder / f"C_threshold_sweep_{label.lower().replace(' ', '_')}.csv", index=False)

    fig, ax = plt.subplots(figsize=(8, 5))
    for metric in ("precision", "recall", "f1", "balanced_accuracy"):
        ax.plot(curve["probability_cutoff"], curve[metric], marker="o", label=metric.replace("_", " ").title())
    ax.set_xlabel("Probability threshold")
    ax.set_ylabel("Metric value")
    ax.set_ylim(0, 1)
    ax.set_title(f"Decision-threshold sensitivity: {label}")
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_folder / f"C_threshold_profile_{label.lower().replace(' ', '_')}.png", dpi=180)
    plt.close(fig)
    return curve


def run_calibration_experiment(table, split_code, test_fraction, output_folder):
    inputs = table[MEASURES]
    labels = table[OUTCOME_NAME]
    x_dev, x_hold, y_dev, y_hold = train_test_split(
        inputs,
        labels,
        test_size=test_fraction,
        stratify=labels,
        random_state=263
    )

    cv_plan = StratifiedKFold(n_splits=4, shuffle=True, random_state=263)
    summaries = []
    artifact_folder = output_folder / "C_model_checks"
    artifact_folder.mkdir(exist_ok=True)

    for display_name, (learner, parameter_map) in classifier_candidates(y_dev).items():
        base = Pipeline([
            ("missing_value_repair", SimpleImputer(strategy="median", add_indicator=True)),
            ("estimator", learner)
        ])
        tuning = RandomizedSearchCV(
            estimator=base,
            param_distributions=parameter_map,
            n_iter=8,
            scoring="roc_auc",
            cv=cv_plan,
            n_jobs=-1,
            random_state=263,
            refit=True
        )
        print(f"Optimising {display_name} for {split_code}")
        tuning.fit(x_dev, y_dev)

        try:
            calibrated = CalibratedClassifierCV(estimator=tuning.best_estimator_, method="sigmoid", cv=4)
        except TypeError:
            calibrated = CalibratedClassifierCV(base_estimator=tuning.best_estimator_, method="sigmoid", cv=4)
        calibrated.fit(x_dev, y_dev)

        calibrated_probabilities = calibrated.predict_proba(x_hold)[:, 1]
        binary_decisions = (calibrated_probabilities >= 0.5).astype(int)
        reliability_analysis(y_hold, calibrated_probabilities, f"{display_name}_{split_code}", artifact_folder)
        threshold_frame = threshold_diagnostics(y_hold, calibrated_probabilities, f"{display_name}_{split_code}", artifact_folder)

        result = {
            "partition": split_code,
            "learner": display_name,
            "cv_auc_before_calibration": float(tuning.best_score_),
            "holdout_accuracy_at_0_50": float(accuracy_score(y_hold, binary_decisions)),
            "holdout_balanced_accuracy_at_0_50": float(balanced_accuracy_score(y_hold, binary_decisions)),
            "holdout_precision_at_0_50": float(precision_score(y_hold, binary_decisions, zero_division=0)),
            "holdout_recall_at_0_50": float(recall_score(y_hold, binary_decisions, zero_division=0)),
            "holdout_f1_at_0_50": float(f1_score(y_hold, binary_decisions, zero_division=0)),
            "holdout_roc_auc": float(roc_auc_score(y_hold, calibrated_probabilities)),
            "holdout_brier_score": float(brier_score_loss(y_hold, calibrated_probabilities)),
            "threshold_with_highest_f1_on_holdout_diagnostic": float(threshold_frame.loc[threshold_frame["f1"].idxmax(), "probability_cutoff"])
        }
        summaries.append(result)

        short = f"{split_code}_{display_name.lower()}"
        pd.DataFrame(classification_report(y_hold, binary_decisions, output_dict=True)).T.to_csv(artifact_folder / f"C_report_{short}.csv")
        pd.DataFrame([tuning.best_params_]).to_json(artifact_folder / f"C_parameters_{short}.json", orient="records", indent=2)

        matrix = ConfusionMatrixDisplay(
            confusion_matrix(y_hold, binary_decisions),
            display_labels=["Class 0", "Class 1"]
        )
        matrix.plot(cmap="Blues", colorbar=False)
        plt.title(f"{display_name}: calibrated 0.50 decision rule")
        plt.tight_layout()
        plt.savefig(artifact_folder / f"C_confusion_{short}.png", dpi=180)
        plt.close()

    return summaries


def perform_probability_study():
    options = argument_bundle()
    output_folder = Path(options.output).expanduser()
    output_folder.mkdir(parents=True, exist_ok=True)
    source = workbook_location(options.input)
    data = harvest_table(source, output_folder)
    create_visual_summary(data, output_folder)

    complete_results = []
    for label, holdout in (("70_30", 0.30), ("80_20", 0.20)):
        complete_results.extend(run_calibration_experiment(data, label, holdout, output_folder))

    results = pd.DataFrame(complete_results)
    results.to_csv(output_folder / "C_calibration_summary.csv", index=False)
    (output_folder / "C_best_observed_result.json").write_text(
        json.dumps(results.sort_values("holdout_brier_score").iloc[0].to_dict(), indent=2),
        encoding="utf-8"
    )

    fig, ax = plt.subplots(figsize=(8, 5))
    sns.barplot(data=results, x="learner", y="holdout_brier_score", hue="partition", ax=ax)
    ax.set_title("Probability error after sigmoid calibration")
    ax.set_ylabel("Brier score (lower is better)")
    ax.set_xlabel("Learning algorithm")
    fig.tight_layout()
    fig.savefig(output_folder / "C_brier_score_comparison.png", dpi=180)
    plt.close(fig)

    print(results.to_string(index=False))
    print(f"Finished. Files are available in {output_folder.resolve()}")


if __name__ == "__main__":
    perform_probability_study()
