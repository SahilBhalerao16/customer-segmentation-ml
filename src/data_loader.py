"""Load customer CSV into SQLite."""
from __future__ import annotations

from pathlib import Path

import pandas as pd
from sqlalchemy import create_engine

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
DB_PATH = ROOT / "data" / "customers.db"


def get_engine():
    return create_engine(f"sqlite:///{DB_PATH}")


def load_all() -> None:
    csv = RAW / "customers.csv"
    if not csv.exists():
        raise FileNotFoundError(f"{csv} missing. Run data/generate_data.py first.")
    df = pd.read_csv(csv)
    df.to_sql("customers", get_engine(), if_exists="replace", index=False)
    print(f"Loaded {len(df):,} rows into 'customers' at {DB_PATH}")


if __name__ == "__main__":
    load_all()
