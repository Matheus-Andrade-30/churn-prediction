"""Testes unitários para o pré-processamento."""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pandas as pd
import numpy as np
import pytest
from data.preprocessor import remove_duplicates, handle_missing_values, encode_target


def sample_df():
    return pd.DataFrame({
        "age": [25, 30, 30, np.nan],
        "contract": ["Month-to-month", "One year", "One year", "Two year"],
        "Churn": ["Yes", "No", "No", "Yes"],
    })


def test_remove_duplicates():
    df = sample_df()
    result = remove_duplicates(df)
    assert len(result) == 3


def test_handle_missing_values():
    df = sample_df()
    result = handle_missing_values(df)
    assert result["age"].isnull().sum() == 0


def test_encode_target_yes_no():
    df = sample_df()
    result = encode_target(df, "Churn")
    assert set(result["Churn"].unique()).issubset({0, 1})
