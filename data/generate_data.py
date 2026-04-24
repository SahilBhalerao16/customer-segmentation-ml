"""Generate synthetic customer RFM + behavioral dataset."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from faker import Faker

SEED = 42
N_CUSTOMERS = 10_000
OUT_DIR = Path(__file__).parent / "raw"


def generate() -> None:
    rng = np.random.default_rng(SEED)
    fake = Faker()
    Faker.seed(SEED)

    # Create latent archetypes to give the clusters real structure
    archetypes = rng.choice(
        ["vip", "loyal", "regular", "bargain", "churned"],
        size=N_CUSTOMERS,
        p=[0.05, 0.20, 0.40, 0.25, 0.10],
    )

    def draw(arch: str) -> tuple[float, int, float, int]:
        if arch == "vip":
            return (rng.integers(1, 15), rng.integers(30, 80), rng.normal(60000, 10000), rng.integers(1500, 3000))
        if arch == "loyal":
            return (rng.integers(5, 40), rng.integers(15, 40), rng.normal(25000, 6000), rng.integers(800, 2000))
        if arch == "regular":
            return (rng.integers(20, 90), rng.integers(5, 20), rng.normal(10000, 3000), rng.integers(300, 1200))
        if arch == "bargain":
            return (rng.integers(15, 120), rng.integers(8, 25), rng.normal(4000, 1200), rng.integers(100, 700))
        return (rng.integers(180, 720), rng.integers(1, 6), rng.normal(2500, 1000), rng.integers(200, 1500))

    rec, freq, mon, tenure = [], [], [], []
    for a in archetypes:
        r, f, m, t = draw(a)
        rec.append(int(r)); freq.append(int(f)); mon.append(max(100.0, float(m))); tenure.append(int(t))

    df = pd.DataFrame({
        "customer_id": [f"C{str(i).zfill(6)}" for i in range(1, N_CUSTOMERS + 1)],
        "customer_name": [fake.name() for _ in range(N_CUSTOMERS)],
        "signup_days_ago": tenure,
        "recency_days": rec,
        "frequency": freq,
        "monetary": np.round(mon, 2),
        "avg_basket_size": np.round(rng.uniform(1.2, 6.5, N_CUSTOMERS), 2),
        "preferred_channel": rng.choice(["Web", "Mobile", "Store", "Phone"], N_CUSTOMERS, p=[0.45, 0.35, 0.15, 0.05]),
        "country": rng.choice(["IN", "US", "UK", "DE", "AU", "CA"], N_CUSTOMERS, p=[0.55, 0.15, 0.1, 0.08, 0.07, 0.05]),
    })

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out = OUT_DIR / "customers.csv"
    df.to_csv(out, index=False)
    print(f"Wrote {len(df):,} customers -> {out}")


if __name__ == "__main__":
    generate()
