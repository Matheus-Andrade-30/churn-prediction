"""Geração de dataset sintético de churn para telecomunicações."""

import numpy as np
import pandas as pd
from pathlib import Path

np.random.seed(42)
N = 5000

# ── Dados demográficos ────────────────────────────────────────────────────────
customer_id = [f"CLI-{str(i).zfill(5)}" for i in range(1, N + 1)]
gender = np.random.choice(["Male", "Female"], size=N)
senior_citizen = np.random.choice([0, 1], size=N, p=[0.84, 0.16])
partner = np.random.choice(["Yes", "No"], size=N, p=[0.48, 0.52])
dependents = np.random.choice(["Yes", "No"], size=N, p=[0.30, 0.70])

# ── Dados de contrato ─────────────────────────────────────────────────────────
tenure = np.random.randint(1, 73, size=N)
contract = np.random.choice(
    ["Month-to-month", "One year", "Two year"],
    size=N,
    p=[0.55, 0.25, 0.20],
)
paperless_billing = np.random.choice(["Yes", "No"], size=N, p=[0.60, 0.40])
payment_method = np.random.choice(
    ["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"],
    size=N,
    p=[0.34, 0.23, 0.22, 0.21],
)

# ── Serviços ──────────────────────────────────────────────────────────────────
phone_service = np.random.choice(["Yes", "No"], size=N, p=[0.90, 0.10])
multiple_lines = np.where(
    phone_service == "No", "No phone service",
    np.random.choice(["Yes", "No"], size=N, p=[0.42, 0.58])
)
internet_service = np.random.choice(
    ["DSL", "Fiber optic", "No"],
    size=N,
    p=[0.35, 0.44, 0.21],
)

def internet_dependent(col_yes_prob):
    return np.where(
        internet_service == "No", "No internet service",
        np.random.choice(["Yes", "No"], size=N, p=[col_yes_prob, 1 - col_yes_prob])
    )

online_security  = internet_dependent(0.29)
online_backup    = internet_dependent(0.34)
device_protection = internet_dependent(0.34)
tech_support     = internet_dependent(0.29)
streaming_tv     = internet_dependent(0.38)
streaming_movies = internet_dependent(0.39)

# ── Cobranças ─────────────────────────────────────────────────────────────────
monthly_charges = np.round(
    np.where(internet_service == "No", np.random.uniform(20, 35, N),
    np.where(internet_service == "DSL", np.random.uniform(45, 75, N),
             np.random.uniform(70, 110, N))),
    2
)
# Alguns clientes com TotalCharges em branco (recém chegados)
total_charges_raw = np.round(monthly_charges * tenure + np.random.normal(0, 50, N), 2)
total_charges = np.where(tenure <= 1, np.nan, total_charges_raw)

# ── Churn (variável alvo) — correlacionado com as features ────────────────────
churn_prob = (
    0.05
    + 0.20 * (contract == "Month-to-month")
    - 0.08 * (contract == "Two year")
    + 0.15 * (internet_service == "Fiber optic")
    - 0.05 * (online_security == "Yes")
    - 0.05 * (tech_support == "Yes")
    - 0.003 * tenure
    + 0.001 * monthly_charges
    + 0.05 * senior_citizen
    + 0.07 * (payment_method == "Electronic check")
)
churn_prob = np.clip(churn_prob, 0.02, 0.90)
churn = np.where(np.random.rand(N) < churn_prob, "Yes", "No")

# ── Montar DataFrame ──────────────────────────────────────────────────────────
df = pd.DataFrame({
    "customerID": customer_id,
    "gender": gender,
    "SeniorCitizen": senior_citizen,
    "Partner": partner,
    "Dependents": dependents,
    "tenure": tenure,
    "PhoneService": phone_service,
    "MultipleLines": multiple_lines,
    "InternetService": internet_service,
    "OnlineSecurity": online_security,
    "OnlineBackup": online_backup,
    "DeviceProtection": device_protection,
    "TechSupport": tech_support,
    "StreamingTV": streaming_tv,
    "StreamingMovies": streaming_movies,
    "Contract": contract,
    "PaperlessBilling": paperless_billing,
    "PaymentMethod": payment_method,
    "MonthlyCharges": monthly_charges,
    "TotalCharges": total_charges,
    "Churn": churn,
})

# ── Salvar ────────────────────────────────────────────────────────────────────
output_path = Path(__file__).parent / "data" / "raw" / "churn.csv"
output_path.parent.mkdir(parents=True, exist_ok=True)
df.to_csv(output_path, index=False)

print(f"Dataset gerado: {output_path}")
print(f"Shape: {df.shape}")
print(f"\nDistribuição do Churn:")
print(df["Churn"].value_counts())
print(f"\nTaxa de churn: {df['Churn'].eq('Yes').mean():.1%}")
