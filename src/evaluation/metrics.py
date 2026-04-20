"""Avaliação e comparação dos modelos."""

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    roc_curve,
    classification_report,
)

FIGURES_PATH = Path(__file__).resolve().parents[2] / "reports" / "figures"


def evaluate_model(model, X_test, y_test) -> dict:
    """Retorna as principais métricas de classificação."""
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1] if hasattr(model, "predict_proba") else y_pred

    return {
        "Accuracy": accuracy_score(y_test, y_pred),
        "Precision": precision_score(y_test, y_pred, zero_division=0),
        "Recall": recall_score(y_test, y_pred, zero_division=0),
        "F1": f1_score(y_test, y_pred, zero_division=0),
        "AUC-ROC": roc_auc_score(y_test, y_proba),
    }


def evaluate_all(trained_models: dict, X_test, y_test) -> pd.DataFrame:
    """Avalia todos os modelos e retorna um DataFrame comparativo."""
    results = {}
    for name, model in trained_models.items():
        results[name] = evaluate_model(model, X_test, y_test)
    return pd.DataFrame(results).T.sort_values("AUC-ROC", ascending=False)


def plot_confusion_matrix(model, X_test, y_test, model_name: str = "Model") -> None:
    FIGURES_PATH.mkdir(parents=True, exist_ok=True)
    y_pred = model.predict(X_test)
    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=["No Churn", "Churn"], yticklabels=["No Churn", "Churn"])
    plt.title(f"Matriz de Confusão — {model_name}")
    plt.ylabel("Real")
    plt.xlabel("Predito")
    plt.tight_layout()
    plt.savefig(FIGURES_PATH / f"confusion_matrix_{model_name.lower().replace(' ', '_')}.png")
    plt.close()


def plot_roc_curves(trained_models: dict, X_test, y_test) -> None:
    FIGURES_PATH.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(9, 7))
    for name, model in trained_models.items():
        if hasattr(model, "predict_proba"):
            y_proba = model.predict_proba(X_test)[:, 1]
            fpr, tpr, _ = roc_curve(y_test, y_proba)
            auc = roc_auc_score(y_test, y_proba)
            plt.plot(fpr, tpr, label=f"{name} (AUC={auc:.3f})")
    plt.plot([0, 1], [0, 1], "k--")
    plt.xlabel("Taxa de Falsos Positivos")
    plt.ylabel("Taxa de Verdadeiros Positivos")
    plt.title("Curvas ROC — Comparação de Modelos")
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(FIGURES_PATH / "roc_curves.png")
    plt.close()
    print("Curvas ROC salvas.")


def print_classification_report(model, X_test, y_test) -> None:
    y_pred = model.predict(X_test)
    print(classification_report(y_test, y_pred, target_names=["No Churn", "Churn"]))
