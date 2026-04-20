"""Treinamento dos modelos de classificação."""

import joblib
from pathlib import Path
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier

MODELS_PATH = Path(__file__).resolve().parents[2] / "models"


def get_models() -> dict:
    """Retorna os modelos candidatos com class_weight balanceado onde suportado."""
    return {
        "LogisticRegression": LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42),
        "DecisionTree": DecisionTreeClassifier(class_weight="balanced", random_state=42),
        "RandomForest": RandomForestClassifier(n_estimators=100, class_weight="balanced", random_state=42),
        "GradientBoosting": GradientBoostingClassifier(n_estimators=100, random_state=42),
        "XGBoost": XGBClassifier(n_estimators=100, scale_pos_weight=3, eval_metric="logloss", random_state=42),
        "LightGBM": LGBMClassifier(n_estimators=100, class_weight="balanced", random_state=42, verbose=-1),
    }


def train_model(model, X_train, y_train):
    """Treina um único modelo."""
    model.fit(X_train, y_train)
    return model


def train_all(X_train, y_train) -> dict:
    """Treina todos os modelos candidatos e retorna um dicionário com eles."""
    models = get_models()
    trained = {}
    for name, model in models.items():
        print(f"Treinando {name}...")
        trained[name] = train_model(model, X_train, y_train)
    return trained


def save_model(model, filename: str) -> None:
    """Serializa o modelo em models/."""
    MODELS_PATH.mkdir(parents=True, exist_ok=True)
    path = MODELS_PATH / filename
    joblib.dump(model, path)
    print(f"Modelo salvo em: {path}")


def load_model(filename: str):
    """Carrega um modelo serializado de models/."""
    path = MODELS_PATH / filename
    if not path.exists():
        raise FileNotFoundError(f"Modelo não encontrado: {path}")
    return joblib.load(path)
