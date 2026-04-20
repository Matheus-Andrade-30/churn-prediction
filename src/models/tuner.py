"""Tuning de hiperparâmetros com RandomizedSearchCV + SMOTE dentro do CV."""

from imblearn.pipeline import Pipeline as ImbPipeline
from imblearn.over_sampling import SMOTE
from sklearn.model_selection import RandomizedSearchCV
from sklearn.ensemble import GradientBoostingClassifier
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier

PARAM_GRIDS = {
    "GradientBoosting": {
        "clf__n_estimators": [100, 200, 300],
        "clf__learning_rate": [0.01, 0.05, 0.1, 0.2],
        "clf__max_depth": [3, 4, 5, 6],
        "clf__min_samples_split": [2, 5, 10],
        "clf__min_samples_leaf": [1, 2, 4],
        "clf__subsample": [0.7, 0.8, 0.9, 1.0],
    },
    "XGBoost": {
        "clf__n_estimators": [100, 200, 300],
        "clf__learning_rate": [0.01, 0.05, 0.1, 0.2],
        "clf__max_depth": [3, 4, 5, 6],
        "clf__min_child_weight": [1, 3, 5],
        "clf__subsample": [0.7, 0.8, 0.9, 1.0],
        "clf__colsample_bytree": [0.6, 0.7, 0.8, 1.0],
        "clf__gamma": [0, 0.1, 0.3, 0.5],
    },
    "LightGBM": {
        "clf__n_estimators": [100, 200, 300],
        "clf__learning_rate": [0.01, 0.05, 0.1, 0.2],
        "clf__max_depth": [-1, 4, 6, 8],
        "clf__num_leaves": [31, 50, 70, 100],
        "clf__min_child_samples": [10, 20, 30],
        "clf__subsample": [0.7, 0.8, 0.9, 1.0],
        "clf__colsample_bytree": [0.6, 0.7, 0.8, 1.0],
    },
}

BASE_MODELS = {
    "GradientBoosting": GradientBoostingClassifier(random_state=42),
    "XGBoost": XGBClassifier(scale_pos_weight=3, eval_metric="logloss", random_state=42),
    "LightGBM": LGBMClassifier(class_weight="balanced", random_state=42, verbose=-1),
}


def _make_pipeline(model):
    """Envolve o modelo num pipeline com SMOTE aplicado dentro de cada fold."""
    return ImbPipeline([
        ("smote", SMOTE(random_state=42)),
        ("clf", model),
    ])


def tune_model(name: str, X_train, y_train, n_iter: int = 50, cv: int = 5, scoring: str = "roc_auc"):
    """Executa RandomizedSearchCV com SMOTE dentro do CV e retorna o melhor estimador."""
    pipeline = _make_pipeline(BASE_MODELS[name])
    param_grid = PARAM_GRIDS[name]

    search = RandomizedSearchCV(
        estimator=pipeline,
        param_distributions=param_grid,
        n_iter=n_iter,
        scoring=scoring,
        cv=cv,
        random_state=42,
        n_jobs=-1,
        verbose=1,
    )
    search.fit(X_train, y_train)
    print(f"  Melhores params: {search.best_params_}")
    print(f"  Melhor AUC-ROC (CV): {search.best_score_:.4f}")
    return search.best_estimator_


def tune_all(X_train, y_train, n_iter: int = 50, cv: int = 5) -> dict:
    """Faz tuning de todos os modelos de boosting e retorna os melhores pipelines."""
    tuned = {}
    for name in BASE_MODELS:
        print(f"\nTunando {name}...")
        tuned[name] = tune_model(name, X_train, y_train, n_iter=n_iter, cv=cv)
    return tuned
