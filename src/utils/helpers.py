"""Funções utilitárias compartilhadas."""

import random
import numpy as np


def set_seed(seed: int = 42) -> None:
    """Garante reprodutibilidade dos experimentos."""
    random.seed(seed)
    np.random.seed(seed)


def display_dataframe_info(df) -> None:
    """Exibe informações básicas sobre o DataFrame."""
    print(f"Shape: {df.shape}")
    print(f"\nTipos de dados:\n{df.dtypes}")
    print(f"\nValores nulos:\n{df.isnull().sum()}")
    print(f"\nEstatísticas descritivas:\n{df.describe()}")
