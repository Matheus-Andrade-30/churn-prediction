"""Pipeline principal de treinamento e avaliação."""

from data.loader import load_raw_data, save_processed_data
from data.preprocessor import (
    drop_id_columns,
    remove_duplicates,
    handle_missing_values,
    encode_categoricals,
    encode_target,
    split_data,
    scale_features,
    apply_smote,
)
from features.feature_engineering import apply_all
from models.trainer import train_all, save_model
from models.tuner import tune_all
from evaluation.metrics import evaluate_all, plot_roc_curves, plot_confusion_matrix
from evaluation.explainer import explain_model
from utils.helpers import set_seed

# ── Configuração ──────────────────────────────────────────────────────────────
RAW_FILENAME = "churn.csv"      # Coloque seu CSV em data/raw/
TARGET_COL = "Churn"
SEED = 42

set_seed(SEED)

# ── 1. Carregamento ───────────────────────────────────────────────────────────
print("=== Carregando dados ===")
df = load_raw_data(RAW_FILENAME)

# ── 2. Pré-processamento ──────────────────────────────────────────────────────
print("\n=== Pré-processamento ===")
df = drop_id_columns(df)
df = remove_duplicates(df)
df = handle_missing_values(df)
df = encode_target(df, TARGET_COL)

# ── 3. Feature Engineering ────────────────────────────────────────────────────
print("\n=== Feature Engineering ===")
df = apply_all(df)
df = encode_categoricals(df, TARGET_COL)

save_processed_data(df, "churn_processed.csv")

# ── 4. Split ──────────────────────────────────────────────────────────────────
print("\n=== Divisão treino/teste ===")
X_train, X_test, y_train, y_test = split_data(df, TARGET_COL)
X_train_scaled, X_test_scaled, scaler = scale_features(X_train, X_test)
print(f"Treino: {X_train.shape} | Teste: {X_test.shape}")

# ── 4b. Balanceamento ─────────────────────────────────────────────────────────
print("\n=== Balanceamento (SMOTE) ===")
X_train_balanced, y_train_balanced = apply_smote(X_train_scaled, y_train, SEED)

# ── 5. Treinamento base ───────────────────────────────────────────────────────
print("\n=== Treinamento dos modelos (base) ===")
trained_models = train_all(X_train_balanced, y_train_balanced)

# ── 6. Tuning de hiperparâmetros ──────────────────────────────────────────────
# Passa dados originais (sem SMOTE): o Pipeline aplica SMOTE dentro de cada fold
print("\n=== Tuning de hiperparâmetros (GradientBoosting, XGBoost, LightGBM) ===")
tuned_models = tune_all(X_train_scaled, y_train, n_iter=50, cv=5)
trained_models.update(tuned_models)  # substitui versões base pelas tunadas

# ── 7. Avaliação ──────────────────────────────────────────────────────────────
print("\n=== Avaliação ===")
results = evaluate_all(trained_models, X_test_scaled, y_test)
print(results.to_string())

plot_roc_curves(trained_models, X_test_scaled, y_test)

# ── 8. Salvar melhor modelo ───────────────────────────────────────────────────
best_model_name = results.index[0]
best_model = trained_models[best_model_name]
plot_confusion_matrix(best_model, X_test_scaled, y_test, best_model_name)

print(f"\nMelhor modelo: {best_model_name}")
save_model(best_model, "best_model.joblib")
save_model(scaler, "scaler.joblib")

# ── 9. Explicabilidade (SHAP) ─────────────────────────────────────────────────
print("\n=== Explicabilidade (SHAP) ===")
feature_names = list(df.drop(columns=[TARGET_COL]).columns)
explain_model(best_model, X_test_scaled, feature_names, best_model_name)

# Explica também o melhor modelo tree-based tunado para comparação
tree_candidates = ["GradientBoosting", "XGBoost", "LightGBM"]
best_tree_name = results.loc[results.index.isin(tree_candidates)].index[0]
if best_tree_name != best_model_name:
    explain_model(trained_models[best_tree_name], X_test_scaled, feature_names, best_tree_name)
