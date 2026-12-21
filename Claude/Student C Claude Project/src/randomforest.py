"""Random Forest implementation (separate from XGBoost on purpose)."""
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold, validation_curve
from sklearn.pipeline import Pipeline

from preprocessing import SEED

NAME = "Random Forest"
N_ITER = 30

# Regularisation / complexity controls searched: depth, leaf size, feature subsampling,
# bootstrap sample size and number of trees.
PARAM_DISTRIBUTIONS = {
    "model__n_estimators": [200, 300, 500],
    "model__max_depth": [3, 4, 5, 6, 8, 10, 14, None],
    "model__min_samples_leaf": [1, 2, 3, 5, 8, 12],
    "model__max_features": ["sqrt", "log2", 0.5],
    "model__max_samples": [None, 0.7, 0.85],
    "model__criterion": ["gini", "entropy"],
}
COMPLEXITY_PARAM = "model__max_depth"
COMPLEXITY_VALUES = [1, 2, 3, 4, 6, 8, 10, 14, 20]


def build_pipeline(seed=SEED):
    """Imputation is a pipeline step, so it is re-fitted on training data in every CV fold."""
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
        ("model", RandomForestClassifier(random_state=seed, n_jobs=1)),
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
