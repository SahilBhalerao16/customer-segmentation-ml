# Customer Segmentation with Machine Learning

Unsupervised segmentation of 10k synthetic customers using RFM + behavioral
features, KMeans, and PCA visualization. Served as an interactive Streamlit app.

## Problem
Marketing teams need to target the right customers with the right offer.
This project groups customers by purchase behavior so campaigns can be tailored
to segments like *VIP*, *Loyal*, *Regular*, *Bargain-seeker*, and *At-Risk*.

## Approach
1. Generate realistic customer data with hidden archetypes
2. Log-scale skewed features (`monetary`, `frequency`) + `StandardScaler`
3. Pick `k` via elbow & silhouette
4. Fit `KMeans`, project to 2D with `PCA`
5. Auto-label each cluster using an RFM heuristic
6. Expose everything in a Streamlit app with live `k` slider

## Tech stack
**Python** · **Pandas** · **Scikit-learn** (KMeans, PCA, silhouette) ·
**SQL (SQLite)** · **Streamlit** · **Plotly** · **Jupyter** · **Power BI** (spec)

## Project structure
```
customer-segmentation-ml/
├── data/generate_data.py        # archetype-based synthetic RFM data
├── src/
│   ├── data_loader.py           # CSV → SQLite
│   ├── transform.py             # feature list + log scaling
│   └── analysis.py              # KMeans + PCA + labeling
├── sql/queries.sql              # NTILE RFM bucketing etc.
├── notebooks/eda.ipynb
├── app/streamlit_app.py         # k slider, PCA scatter, segment profiles
└── powerbi/                     # Power BI rebuild guide
```

## How to run
```bash
pip install -r requirements.txt
python data/generate_data.py
python -m src.data_loader
streamlit run app/streamlit_app.py
```

## Dashboard features
- Live `k` slider (2–8) — re-clusters on change (cached)
- Elbow + silhouette charts to justify `k`
- 2D PCA scatter coloured by segment
- Segment profile table (mean of raw features) + size donut
- Auto-named segments (VIP / Loyal / Regular / Bargain / At-Risk)

## Author
**Sahil Bhalerao** — [LinkedIn](https://www.linkedin.com/in/sahil-bhalerao-0052151b8/)

## License
MIT
