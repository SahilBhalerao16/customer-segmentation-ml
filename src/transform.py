"""Prepare customer features for clustering."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .data_loader import get_engine

FEATURES = ["recency_days", "frequency", "monetary", "avg_basket_size", "signup_days_ago"]


def load_customers() -> pd.DataFrame:
    return pd.read_sql("SELECT * FROM customers", get_engine())


def log_scale_features(df: pd.DataFrame) -> pd.DataFrame:
    """Log1p on skewed monetary/frequency before standardisation."""
    out = df.copy()
    out["monetary"] = np.log1p(out["monetary"])
    out["frequency"] = np.log1p(out["frequency"])
    return out
