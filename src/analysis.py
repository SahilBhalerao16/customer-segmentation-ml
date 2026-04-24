"""KMeans clustering pipeline + profile utilities."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

from .transform import FEATURES, load_customers, log_scale_features


@dataclass
class ClusterResult:
    df: pd.DataFrame           # original + 'cluster' + pca1/pca2
    k: int
    inertia: float
    silhouette: float
    centers: pd.DataFrame      # un-scaled center estimates for interpretation


def _prepare_matrix(df: pd.DataFrame):
    scaled_src = log_scale_features(df)
    X = scaled_src[FEATURES].values
    scaler = StandardScaler().fit(X)
    return scaler.transform(X), scaler


def elbow_scores(df: pd.DataFrame, k_range=range(2, 9)) -> pd.DataFrame:
    X, _ = _prepare_matrix(df)
    rows = []
    for k in k_range:
        km = KMeans(n_clusters=k, n_init=10, random_state=42).fit(X)
        sil = silhouette_score(X, km.labels_) if k > 1 else np.nan
        rows.append({"k": k, "inertia": float(km.inertia_), "silhouette": float(sil)})
    return pd.DataFrame(rows)


def fit(df: pd.DataFrame, k: int = 5) -> ClusterResult:
    X, _ = _prepare_matrix(df)
    km = KMeans(n_clusters=k, n_init=10, random_state=42).fit(X)
    pca = PCA(n_components=2, random_state=42).fit(X)
    coords = pca.transform(X)

    out = df.copy()
    out["cluster"] = km.labels_
    out["pca1"] = coords[:, 0]
    out["pca2"] = coords[:, 1]

    centers = (out.groupby("cluster")[FEATURES].mean()
                 .round(2).reset_index())

    return ClusterResult(
        df=out,
        k=k,
        inertia=float(km.inertia_),
        silhouette=float(silhouette_score(X, km.labels_)),
        centers=centers,
    )


def label_segments(centers: pd.DataFrame) -> dict[int, str]:
    """Heuristic name per cluster based on monetary/frequency/recency ranking."""
    c = centers.copy()
    c["score"] = c["monetary"].rank() + c["frequency"].rank() - c["recency_days"].rank()
    ordered = c.sort_values("score", ascending=False).reset_index(drop=True)
    names = ["VIP", "Loyal", "Regular", "Bargain", "At-Risk", "Churned", "Dormant", "New"]
    mapping = {}
    for i, row in ordered.iterrows():
        mapping[int(row["cluster"])] = names[i] if i < len(names) else f"Segment {i}"
    return mapping
