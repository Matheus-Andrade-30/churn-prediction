"""Limpeza e pré-processamento dos dados."""

import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from imblearn.over_sampling import SMOTE


def drop_id_columns(df: pd.DataFrame, id_col: str = "customerID") -> pd.DataFrame:
    if id_col in df.columns:
        df = df.drop(columns=[id_col])
        print(f"Coluna '{id_col}' removida.")
    return df


def remove_duplicates(df: pd.DataFrame) -> pd.DataFrame:
    before = len(df)
    df = df.drop_duplicates()
    print(f"Duplicatas removidas: {before - len(df)}")
    return df


def handle_missing_values(df: pd.DataFrame) -> pd.DataFrame:
    """Trata valores nulos: numéricos pela mediana, categóricos pela moda."""
    for col in df.columns:
        if df[col].isnull().sum() == 0:
            continue
        if df[col].dtype in [np.float64, np.int64]:
            df[col] = df[col].fillna(df[col].median())
        else:
            df[col] = df[col].fillna(df[col].mode()[0])
    return df


def encode_categoricals(df: pd.DataFrame, target_col: str = "Churn") -> pd.DataFrame:
    """Aplica Label Encoding nas colunas categóricas (exceto o target)."""
    cat_cols = df.select_dtypes(include=["object", "category"]).columns.tolist()
    if target_col in cat_cols:
        cat_cols.remove(target_col)
    le = LabelEncoder()
    for col in cat_cols:
        df[col] = le.fit_transform(df[col].astype(str))
    return df


def encode_target(df: pd.DataFrame, target_col: str = "Churn") -> pd.DataFrame:
    """Garante que o target seja binário (0/1)."""
    if df[target_col].dtype == object:
        df[target_col] = df[target_col].map({"Yes": 1, "No": 0, "True": 1, "False": 0})
    return df


def split_data(
    df: pd.DataFrame,
    target_col: str = "Churn",
    test_size: float = 0.2,
    random_state: int = 42,
):
    """Divide o DataFrame em treino e teste."""
    X = df.drop(columns=[target_col])
    y = df[target_col]
    return train_test_split(X, y, test_size=test_size, stratify=y, random_state=random_state)


def scale_features(X_train, X_test):
    """Normaliza as features com StandardScaler."""
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    return X_train_scaled, X_test_scaled, scaler


def apply_smote(X_train, y_train, random_state: int = 42):
    """Aplica SMOTE para balancear as classes no conjunto de treino."""
    before = y_train.value_counts().to_dict()
    smote = SMOTE(random_state=random_state)
    X_res, y_res = smote.fit_resample(X_train, y_train)
    after = pd.Series(y_res).value_counts().to_dict()
    print(f"SMOTE: {before} -> {after}")
    return X_res, y_res
