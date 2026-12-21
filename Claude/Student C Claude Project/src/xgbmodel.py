"""XGBoost implementation (separate from Random Forest on purpose)."""
import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold, validation_curve
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

from preprocessing import SEED

NAME = "XGBoost"
N_ITER = 40

# Complexity and regularisation: depth, learning rate x rounds, row/column subsampling,
# minimum child weight, gamma (split penalty), L1 (alpha) and L2 (lambda) penalties.
PARAM_DISTRIBUTIONS = {
    "model__n_estimators": [100, 200, 300, 400, 600],
    "model__learning_rate": [0.01, 0.02, 0.03, 0.05, 0.08, 0.1],
    "model__max_depth": [2, 3, 4, 5],
    "model__min_child_weight": [1, 3, 5, 8],
    "model__subsample": [0.6, 0.8, 1.0],
    "model__colsample_bytree": [0.6, 0.8, 1.0],
    "model__gamma": [0, 0.1, 0.3, 1.0],
    "model__reg_lambda": [0.5, 1, 2, 5, 10],
    "model__reg_alpha": [0, 0.1, 0.5, 1.0],
}
COMPLEXITY_PARAM = "model__max_depth"
COMPLEXITY_VALUES = [1, 2, 3, 4, 5, 6, 8]


def build_pipeline(seed=SEED):
    """Same median imputer + missingness indicators as Random Forest, for a fair comparison.
    No class weighting: the aim is trustworthy probabilities; imbalance is handled by thresholds."""
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
        ("model", XGBClassifier(objective="binary:logistic", eval_metric="logloss", tree_method="hist",
                                random_state=seed, n_jobs=1, verbosity=0)),
    ])


def tune(X_train, y_train, seed=SEED, n_iter=N_ITER):
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    search = RandomizedSearchCV(
        build_pipeline(seed), PARAM_DISTRIBUTIONS, n_iter=n_iter, scoring="roc_auc", cv=cv,
        n_jobs=-1, random_state=seed, refit=True, return_train_score=True)
    search.fit(X_train, y_train)
    return search


def complexity_curve(best_pipeline, X_train, y_train, seed=SEED):
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    tr, va = validation_curve(best_pipeline, X_train, y_train, param_name=COMPLEXITY_PARAM,
                              param_range=COMPLEXITY_VALUES, scoring="roc_auc", cv=cv, n_jobs=-1)
    return np.array(COMPLEXITY_VALUES), tr, va


def native_importance(fitted_pipeline):
    return fitted_pipeline.named_steps["model"].feature_importances_
