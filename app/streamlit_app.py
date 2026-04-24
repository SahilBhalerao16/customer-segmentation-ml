"""Interactive customer segmentation dashboard."""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.transform import load_customers, FEATURES
from src.analysis import elbow_scores, fit, label_segments

st.set_page_config(page_title="Customer Segmentation", page_icon="👥", layout="wide")


@st.cache_data(show_spinner="Loading customers...")
def _load() -> pd.DataFrame:
    return load_customers()


@st.cache_data(show_spinner="Scoring k values...")
def _elbow(df: pd.DataFrame) -> pd.DataFrame:
    return elbow_scores(df)


@st.cache_data(show_spinner="Fitting KMeans...")
def _fit(df: pd.DataFrame, k: int):
    return fit(df, k)


st.title("👥 Customer Segmentation with KMeans")
st.caption("RFM + behavioral features · KMeans · PCA visualization · segment profiling")

try:
    df = _load()
except Exception as e:
    st.error(f"Couldn't load data. Run `python data/generate_data.py` then `python -m src.data_loader`. ({e})")
    st.stop()

with st.sidebar:
    st.header("Model controls")
    k = st.slider("Number of clusters (k)", min_value=2, max_value=8, value=5)
    show_elbow = st.checkbox("Show elbow + silhouette chart", value=True)

if show_elbow:
    st.subheader("Choosing k — elbow & silhouette")
    el = _elbow(df)
    c1, c2 = st.columns(2)
    with c1:
        fig = px.line(el, x="k", y="inertia", markers=True, title="Inertia vs k (elbow)")
        st.plotly_chart(fig, use_container_width=True)
    with c2:
        fig = px.line(el, x="k", y="silhouette", markers=True, title="Silhouette vs k")
        st.plotly_chart(fig, use_container_width=True)

res = _fit(df, k)
labels = label_segments(res.centers)
res.df["segment"] = res.df["cluster"].map(labels)

m1, m2, m3 = st.columns(3)
m1.metric("k", res.k)
m2.metric("Inertia", f"{res.inertia:,.0f}")
m3.metric("Silhouette", f"{res.silhouette:.3f}")

st.divider()

st.subheader("Segments in PCA space")
fig = px.scatter(
    res.df, x="pca1", y="pca2", color="segment",
    hover_data=["customer_id", "monetary", "frequency", "recency_days"],
    opacity=0.7,
)
fig.update_layout(height=520)
st.plotly_chart(fig, use_container_width=True)

col_a, col_b = st.columns([2, 1])
with col_a:
    st.subheader("Segment profiles (mean of raw features)")
    profile = (res.df.groupby("segment")[FEATURES + ["customer_id"]]
                     .agg({**{f: "mean" for f in FEATURES}, "customer_id": "count"})
                     .rename(columns={"customer_id": "size"})
                     .round(2)
                     .sort_values("monetary", ascending=False))
    st.dataframe(profile, use_container_width=True)
with col_b:
    st.subheader("Segment sizes")
    sizes = res.df["segment"].value_counts().reset_index()
    sizes.columns = ["segment", "customers"]
    fig = px.pie(sizes, names="segment", values="customers", hole=0.4)
    st.plotly_chart(fig, use_container_width=True)

with st.expander("Segmented customers (sample)"):
    st.dataframe(res.df[["customer_id", "segment", *FEATURES, "country", "preferred_channel"]].head(200),
                 use_container_width=True)

st.caption("Built by Sahil Bhalerao · Python · Pandas · Scikit-learn · Streamlit · Plotly")
