"""Preprocessing module: parsing, cleaning and documentation of the raw workbook.

Everything here is rule-based and row-wise (no statistics are learned from the data),
so it can be applied before the train/test split without leaking information.
Data-driven steps (median imputation, missingness indicators) live inside the model
pipelines and are fitted on training data only (see randomforest.py / xgbmodel.py).
"""
import hashlib
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

SEED = 42
FEATURES = ["Pregnancies", "Glucose", "BloodPressure", "SkinThickness",
            "Insulin", "BMI", "DiabetesPedigreeFunction", "Age"]
TARGET = "Outcome"
RAW_TARGET = "Outcome original label"

# Explicit, auditable target mapping (keys are lower-cased, stripped, de-quoted raw labels).
TARGET_MAP = {
    "1": 1, "1.0": 1, "yes": 1, "true": 1, "positive": 1, "pos": 1,
    "0": 0, "0.0": 0, "no": 0, "false": 0, "negative": 0, "neg": 0,
}

# Text tokens that mean "value not recorded".
MISSING_TOKENS = {"", "?", "na", "n/a", "nan", "none", "null", "missing", "missing value"}

# Physiological plausibility bounds (inclusive). Values outside become missing.
# They catch sentinel codes such as -999 and typing errors such as Age = 500.
PLAUSIBLE_RANGE = {
    "Pregnancies": (0, 20),
    "Glucose": (30, 600),               # mg/dL
    "BloodPressure": (20, 200),         # diastolic, mmHg
    "SkinThickness": (1, 100),          # mm
    "Insulin": (1, 1000),               # mu U/ml
    "BMI": (10, 80),                    # kg/m2
    "DiabetesPedigreeFunction": (0, 5),
    "Age": (0, 120),
}

# Domain-informed handling of exact zeros (NOT every zero is treated as missing):
#  - Glucose, BloodPressure, BMI = 0 are physiologically impossible in a living patient.
#  - SkinThickness = 0 and Insulin = 0 are not credible measurements either; in this
#    well-known diabetes data they act as the "not recorded" code (hundreds of zeros).
#  - Pregnancies = 0 is a valid count and Outcome = 0 is a valid class: they are kept.
ZERO_AS_MISSING = ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]
ZERO_KEPT = ["Pregnancies"]

HEADER_KEYS = {
    "Pregnancies": "pregnan",
    "Glucose": "gluc",
    "BloodPressure": "bloodpress",
    "SkinThickness": "skin",
    "Insulin": "insulin",
    "BMI": "bmi",
    "DiabetesPedigreeFunction": "pedigree",
    "Age": "age",
    TARGET: "outcome",
}


def sha256_of(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def find_header_row(raw, max_rows=15):
    """The workbook has a blank first row; locate the real header row."""
    for i in range(min(max_rows, len(raw))):
        cells = [str(v).lower() for v in raw.iloc[i].tolist()]
        if any("pregnan" in c for c in cells) and any("outcome" in c for c in cells):
            return i
    raise ValueError("No header row containing 'Pregnancies' and 'Outcome' was found.")


def map_columns(columns):
    mapping = {}
    for col in columns:
        key = re.sub(r"[^a-z]", "", str(col).lower())
        for name, frag in HEADER_KEYS.items():
            if frag in key and name not in mapping:
                mapping[name] = col
                break
    missing = [n for n in FEATURES + [TARGET] if n not in mapping]
    if missing:
        raise ValueError(f"Columns not found: {missing}")
    return mapping


def parse_numeric_column(raw):
    """Parse a messy column to float and count each kind of problem found."""
    s = raw.astype("string").str.strip().str.lower()
    was_nan = raw.isna()
    token = s.isin(MISSING_TOKENS) & ~was_nan
    word_zero = s.eq("zero").fillna(False)
    quoted = s.str.contains('"', regex=False).fillna(False)
    s2 = s.str.replace('"', "", regex=False).str.strip()
    s2 = s2.mask(word_zero, "0")
    dec_comma = s2.str.fullmatch(r"[-+]?\d+,\d+").fillna(False)
    s2 = s2.str.replace(",", ".", regex=False)
    num = s2.str.extract(r"^([-+]?\d*\.?\d+)", expand=False)
    has_unit = (num.notna() & ~s2.str.fullmatch(r"[-+]?\d*\.?\d+").fillna(False))
    values = pd.to_numeric(num, errors="coerce").astype(float)
    unparseable = values.isna() & ~was_nan & ~token
    counts = {
        "blank_cells": int(was_nan.sum()),
        "missing_text_tokens": int(token.sum()),
        "word_zero": int(word_zero.sum()),
        "quoted_numbers": int(quoted.sum()),
        "decimal_comma": int(dec_comma.sum()),
        "unit_suffix_removed": int(has_unit.sum()),
        "unparseable_other": int(unparseable.sum()),
    }
    return values, counts


def parse_target(raw):
    s = raw.astype("string").str.strip().str.lower().str.replace('"', "", regex=False)
    mapped = s.map(TARGET_MAP)
    return mapped, s


def load_and_clean(xlsx_path, out_dir=None, verbose=True):
    """Return (clean_df, log_df, info). clean_df keeps the original label text."""
    xlsx_path = Path(xlsx_path)
    raw = pd.read_excel(xlsx_path, header=None, dtype=object)
    header_row = find_header_row(raw)
    body = raw.iloc[header_row + 1:].copy()
    body.columns = [str(c) for c in raw.iloc[header_row]]
    body = body.dropna(how="all").reset_index(drop=True)
    cmap = map_columns(body.columns)

    log = []

    def add(step, column, rows, detail=""):
        log.append({"step": step, "column": column, "rows_affected": int(rows), "detail": detail})

    add("read workbook", "-", len(body),
        f"header detected at zero-based row {header_row}; fully blank rows dropped")

    df = pd.DataFrame(index=body.index)
    for name in FEATURES:
        values, counts = parse_numeric_column(body[cmap[name]])
        df[name] = values
        for k, v in counts.items():
            if v:
                add(f"parse numeric: {k}", name, v)

    # ---- target: explicit mapping, original text preserved ----
    mapped, norm = parse_target(body[cmap[TARGET]])
    df[RAW_TARGET] = body[cmap[TARGET]].astype("string").str.strip()
    df[TARGET] = mapped
    n_bad = int(df[TARGET].isna().sum())
    add("target mapping", TARGET, len(df) - n_bad,
        "mapped with explicit dictionary: " + json.dumps(TARGET_MAP, sort_keys=True))
    if n_bad:
        add("drop rows with unmapped target", TARGET, n_bad, "removed (cannot be used for supervised learning)")
        df = df[df[TARGET].notna()].copy()
    df[TARGET] = df[TARGET].astype(int)
    target_table = (pd.crosstab(norm[df.index].rename("normalised raw label"), df[TARGET].rename("mapped class"))
                    .reset_index())

    # ---- exact duplicate observations (after parsing, before zero/range rules) ----
    key_cols = FEATURES + [TARGET]
    dup = df.duplicated(subset=key_cols, keep="first")
    add("remove exact duplicate observations", "all", int(dup.sum()), "first occurrence kept")
    df = df[~dup].copy()

    # ---- implausible values -> missing ----
    for name in FEATURES:
        lo, hi = PLAUSIBLE_RANGE[name]
        v = df[name]
        # exact zeros that are handled by the zero rule are counted there, not here
        zero_rule = v.eq(0) if name in ZERO_AS_MISSING else pd.Series(False, index=df.index)
        bad = v.notna() & ((v < lo) | (v > hi)) & ~zero_rule
        if bad.any():
            add("out-of-range -> missing", name, int(bad.sum()),
                f"plausible range [{lo}, {hi}]; offending values: {sorted(v[bad].unique().tolist())[:8]}")
            df.loc[bad, name] = np.nan
    for name in ZERO_AS_MISSING:
        z = df[name].eq(0)
        add("zero -> missing (impossible/unrecorded)", name, int(z.sum()), "domain rule")
        df.loc[z, name] = np.nan
    for name in ZERO_KEPT:
        add("zeros kept (valid value)", name, int(df[name].eq(0).sum()), "zero pregnancies is valid")

    df = df.reset_index(drop=True)
    log_df = pd.DataFrame(log)
    info = {
        "input_file": xlsx_path.name,
        "input_sha256": sha256_of(xlsx_path),
        "header_row_zero_based": int(header_row),
        "raw_rows": int(len(body)),
        "rows_after_cleaning": int(len(df)),
        "positive_fraction": float(df[TARGET].mean()),
        "class_counts": {str(k): int(v) for k, v in df[TARGET].value_counts().sort_index().items()},
        "missing_cells_per_feature": {c: int(df[c].isna().sum()) for c in FEATURES},
        "column_mapping": {k: str(v) for k, v in cmap.items()},
    }
    if out_dir is not None:
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        df.to_csv(out_dir / "cleaned dataset.csv", index=False)
        log_df.to_csv(out_dir / "cleaning log.csv", index=False)
        target_table.to_csv(out_dir / "target label mapping check.csv", index=False)
        (out_dir / "dataset inventory.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    if verbose:
        print(log_df.to_string(index=False))
        print(json.dumps({k: info[k] for k in ("raw_rows", "rows_after_cleaning", "positive_fraction")}, indent=2))
    return df, log_df, info


def outlier_table(df):
    """Tukey IQR outlier counts (outliers are reported, not removed: tree models are robust)."""
    rows = []
    for c in FEATURES:
        s = df[c].dropna()
        q1, q3 = s.quantile([0.25, 0.75])
        iqr = q3 - q1
        lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        rows.append({"feature": c, "n_observed": int(s.size), "q1": q1, "median": s.median(), "q3": q3,
                     "lower_fence": lo, "upper_fence": hi,
                     "n_outliers": int(((s < lo) | (s > hi)).sum()),
                     "pct_outliers": round(100 * ((s < lo) | (s > hi)).mean(), 2),
                     "skewness": round(float(s.skew()), 3)})
    return pd.DataFrame(rows)
