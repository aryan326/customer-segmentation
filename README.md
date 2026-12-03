## Customer Segmentation: RFM Analysis & KMeans Clustering

An unsupervised machine learning project using **RFM (Recency, Frequency, Monetary)** analysis and **KMeans clustering** on the UCI Online Retail II dataset (UK online retailer, 2009–2011) to segment ~5,878 customers and guide targeted marketing.

### Dataset & Pipeline

* **Data cleaning:** Started with 1,067,371 raw rows; removed missing IDs, cancellations, invalid quantities/prices, duplicates, and fixed float IDs to get **779,425 rows** and **5,878 customers**.
* **Preprocessing:** Engineered Recency, Frequency, and Monetary features, clipped outliers at the 1st and 99th percentiles, applied `log1p` to reduce skewness, and standardized features with `StandardScaler`.
* **Clustering (`K = 4`):** Evaluated `K = 2` to `10` using inertia and silhouette scores. Chose **4 clusters** (silhouette `0.3707`, second highest after `K = 2`'s `0.4415`) because four segments align better with actionable marketing strategies than two.

### Segments & Actions

| Segment | Customers | Share | Key Action |
| --- | --- | --- | --- |
| **Champions** | 1,220 | 20.8% | Reward and retain high-value repeat buyers. |
| **Promising** | 1,235 | 21.0% | Nudge recent buyers toward repeat habits. |
| **At Risk** | 1,454 | 24.7% | Run time-limited win-back campaigns. |
| **Lost / Inactive** | 1,969 | 33.5% | Survey selectively; suppress low-value inactive users from regular campaigns. |

### App & Usage

* **Streamlit app (`app.py`):** Supports single-customer prediction, batch CSV scoring, segment comparisons, and visualizations using pre-trained artifacts in `models/`.
* **Run locally:** Install dependencies from `requirements.txt` and run `streamlit run app.py` (or run `customer_segmentation.ipynb` with a Kaggle API token to reproduce training).
* **Tech stack:** `pandas`, `numpy`, `scikit-learn`, `matplotlib`, `seaborn`, `joblib`, `Streamlit`, `kagglehub`.
