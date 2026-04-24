# Power BI Dashboard — Customer Segmentation

`.pbix` files must be authored in Power BI Desktop. This folder contains a
placeholder `dashboard.pbix` and a rebuild guide.

## Data source
After running the clustering pipeline (`streamlit run app/streamlit_app.py` or
the notebook), export the segmented dataframe to CSV:

```python
from src.analysis import fit, label_segments
from src.transform import load_customers
res = fit(load_customers(), k=5)
res.df["segment"] = res.df.cluster.map(label_segments(res.centers))
res.df.to_csv("data/raw/customers_segmented.csv", index=False)
```

Then: **Get Data → Text/CSV → customers_segmented.csv**.

## Suggested DAX measures
```DAX
Avg Monetary   = AVERAGE(customers[monetary])
Avg Frequency  = AVERAGE(customers[frequency])
Avg Recency    = AVERAGE(customers[recency_days])
Segment Size   = DISTINCTCOUNT(customers[customer_id])
Segment Share %= DIVIDE([Segment Size], CALCULATE([Segment Size], ALL(customers[segment])))
```

## Suggested pages
1. **Overview** — donut of segment shares + KPI cards per segment
2. **Profiles** — matrix of segment × feature averages with heat-style conditional formatting
3. **Geo / Channel** — stacked bar by country and preferred_channel coloured by segment
4. **Scatter** — pca1 vs pca2 scatter coloured by segment (Custom visual: "Scatter")
