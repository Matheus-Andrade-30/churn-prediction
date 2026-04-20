"""Explicabilidade dos modelos com SHAP."""

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import shap
from pathlib import Path
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from imblearn.pipeline import Pipeline as ImbPipeline

FIGURES_PATH = Path(__file__).resolve().parents[2] / "reports" / "figures"
SHAP_SAMPLE = 500  # amostras para o explainer (performance)


def _extract_clf_and_data(model, X):
    """Extrai o classificador e transforma X se o modelo for um Pipeline."""
    if isinstance(model, (Pipeline, ImbPipeline)):
        steps = list(model.named_steps.items())
        # Aplica todos os transformadores exceto o último passo (clf)
        X_transformed = X
        for name, step in steps[:-1]:
            if hasattr(step, "transform"):
                X_transformed = step.transform(X_transformed)
        clf = steps[-1][1]
        return clf, X_transformed
    return model, X


def _get_explainer(clf, X_background):
    """Escolhe o SHAP Explainer adequado ao tipo de modelo."""
    if isinstance(clf, LogisticRegression):
        return shap.LinearExplainer(clf, X_background)
    # TreeExplainer cobre GradientBoosting, XGBoost, LightGBM, RF
    try:
        return shap.TreeExplainer(clf)
    except Exception:
        return shap.KernelExplainer(clf.predict_proba, shap.sample(X_background, 100))


def compute_shap_values(model, X, feature_names):
    """Calcula os SHAP values para até SHAP_SAMPLE amostras."""
    clf, X_t = _extract_clf_and_data(model, X)

    # Amostra para não travar em datasets grandes
    if X_t.shape[0] > SHAP_SAMPLE:
        idx = np.random.choice(X_t.shape[0], SHAP_SAMPLE, replace=False)
        X_t = X_t[idx]

    explainer = _get_explainer(clf, X_t)
    shap_values = explainer(X_t)

    # Normaliza para sempre ter shape (n_samples, n_features)
    if hasattr(shap_values, "values"):
        vals = shap_values.values
        if vals.ndim == 3:
            vals = vals[:, :, 1]  # classe positiva (churn=1)
        return vals, X_t, feature_names
    return shap_values, X_t, feature_names


def plot_shap_summary(model, X, feature_names, model_name: str = "Model") -> None:
    """Gera o beeswarm plot de SHAP values e salva em reports/figures/."""
    FIGURES_PATH.mkdir(parents=True, exist_ok=True)
    shap_vals, X_t, feat_names = compute_shap_values(model, X, feature_names)

    plt.figure()
    shap.summary_plot(shap_vals, X_t, feature_names=feat_names, show=False)
    plt.title(f"SHAP Summary — {model_name}")
    plt.tight_layout()
    fname = f"shap_summary_{model_name.lower().replace(' ', '_')}.png"
    plt.savefig(FIGURES_PATH / fname, bbox_inches="tight", dpi=150)
    plt.close()
    print(f"SHAP summary salvo: {fname}")


def plot_shap_bar(model, X, feature_names, model_name: str = "Model", top_n: int = 15) -> None:
    """Gera o bar plot de importância média |SHAP| e salva em reports/figures/."""
    FIGURES_PATH.mkdir(parents=True, exist_ok=True)
    shap_vals, X_t, feat_names = compute_shap_values(model, X, feature_names)

    mean_abs = np.abs(shap_vals).mean(axis=0)
    order = np.argsort(mean_abs)[::-1][:top_n]
    top_features = [feat_names[i] for i in order]
    top_values = mean_abs[order]

    plt.figure(figsize=(8, 6))
    plt.barh(top_features[::-1], top_values[::-1], color="steelblue")
    plt.xlabel("Mean |SHAP value|")
    plt.title(f"Top {top_n} Features — {model_name}")
    plt.tight_layout()
    fname = f"shap_bar_{model_name.lower().replace(' ', '_')}.png"
    plt.savefig(FIGURES_PATH / fname, bbox_inches="tight", dpi=150)
    plt.close()
    print(f"SHAP bar chart salvo: {fname}")


def explain_model(model, X, feature_names, model_name: str = "Model") -> None:
    """Gera todos os plots SHAP para um modelo."""
    print(f"\nCalculando SHAP values para {model_name}...")
    plot_shap_summary(model, X, feature_names, model_name)
    plot_shap_bar(model, X, feature_names, model_name)
