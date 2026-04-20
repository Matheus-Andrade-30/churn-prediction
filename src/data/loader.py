"""Carregamento e validação dos dados brutos."""

import pandas as pd
from pathlib import Path

RAW_DATA_PATH = Path(__file__).resolve().parents[2] / "data" / "raw"
PROCESSED_DATA_PATH = Path(__file__).resolve().parents[2] / "data" / "processed"


def load_raw_data(filename: str) -> pd.DataFrame:
    """Carrega o dataset bruto a partir de data/raw/."""
    filepath = RAW_DATA_PATH / filename
    if not filepath.exists():
        raise FileNotFoundError(f"Arquivo não encontrado: {filepath}")
    return pd.read_csv(filepath)


def save_processed_data(df: pd.DataFrame, filename: str) -> None:
    """Salva o DataFrame processado em data/processed/."""
    PROCESSED_DATA_PATH.mkdir(parents=True, exist_ok=True)
    df.to_csv(PROCESSED_DATA_PATH / filename, index=False)
    print(f"Dados salvos em: {PROCESSED_DATA_PATH / filename}")


def load_processed_data(filename: str) -> pd.DataFrame:
    """Carrega o dataset processado a partir de data/processed/."""
    filepath = PROCESSED_DATA_PATH / filename
    if not filepath.exists():
        raise FileNotFoundError(f"Arquivo não encontrado: {filepath}")
    return pd.read_csv(filepath)
