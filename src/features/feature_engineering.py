"""Engenharia de features para o modelo de churn."""

import pandas as pd
import numpy as np


def create_tenure_groups(df: pd.DataFrame, tenure_col: str = "tenure") -> pd.DataFrame:
    """Agrupa o tempo de contrato em faixas."""
    if tenure_col not in df.columns:
        return df
    bins = [0, 12, 24, 48, 60, np.inf]
    labels = ["0-12m", "13-24m", "25-48m", "49-60m", "60m+"]
    df["tenure_group"] = pd.cut(df[tenure_col], bins=bins, labels=labels)
    return df


def create_charges_ratio(
    df: pd.DataFrame,
    monthly_col: str = "MonthlyCharges",
    total_col: str = "TotalCharges",
) -> pd.DataFrame:
    """Cria razão entre cobrança mensal e total."""
    if monthly_col in df.columns and total_col in df.columns:
        df[total_col] = pd.to_numeric(df[total_col], errors="coerce")
        df["charges_ratio"] = df[monthly_col] / (df[total_col] + 1)
    return df


def create_services_count(df: pd.DataFrame) -> pd.DataFrame:
    """Conta o número de serviços contratados pelo cliente."""
    service_cols = [
        "PhoneService", "MultipleLines", "InternetService",
        "OnlineSecurity", "OnlineBackup", "DeviceProtection",
        "TechSupport", "StreamingTV", "StreamingMovies",
    ]
    existing = [c for c in service_cols if c in df.columns]
    if existing:
        df["services_count"] = df[existing].apply(
            lambda row: sum(1 for v in row if str(v) not in ["No", "No internet service", "No phone service", "0"]),
            axis=1,
        )
    return df


def apply_all(df: pd.DataFrame) -> pd.DataFrame:
    """Aplica toda a pipeline de feature engineering."""
    df = create_tenure_groups(df)
    df = create_charges_ratio(df)
    df = create_services_count(df)
    return df
