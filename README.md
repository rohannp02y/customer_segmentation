# Customer Segmentation using K-Means Clustering

A machine learning project that segments mall customers into distinct groups using **K-Means Clustering**, based on their **Annual Income** and **Spending Score**. This helps businesses identify target customer groups for personalized marketing strategies.

Tech stack: Python, scikit-learn, pandas, NumPy, Matplotlib, Seaborn.

## How to run

```bash
git clone https://github.com/rohannp02y/customer_segmentation.git
cd customer_segmentation
pip install -r requirements.txt
jupyter notebook customer_segmentation.ipynb
```

You can also predict a customer's cluster from the command line:

```bash
python predict_cluster.py --income 60 --score 80
```

## Problem statement

A mall wants to understand its customer base better. By grouping customers with similar income and spending behaviors, the marketing team can:

- Design targeted campaigns for high-value customers
- Identify customers who spend despite low income
- Understand which groups need different engagement strategies

## Dataset

| Property | Value |
|---|---|
| Total customers | 200 |
| Features | CustomerID, Gender, Age, Annual Income (k$), Spending Score (1–100) |
| Features used for clustering | Annual Income, Spending Score |
| Missing values | None |

## Project structure

```
customer_segmentation/
├── customer_segmentation.ipynb
├── Mall_Customers.csv
├── predict_cluster.py
├── requirements.txt
└── README.md
```

## Approach

1. **Exploratory data analysis** — distributions, gender split, correlation heatmap, pairplot.
2. **Feature selection** — Annual Income and Spending Score (best 2D separation).
3. **Elbow method** — tested k = 1 to 10; the elbow was at k = 5.
4. **K-Means training** — `KMeans(n_clusters=5, init='k-means++', random_state=42)`.
5. **Visualization** — scatter plot with centroids.
6. **Prediction** — nearest-centroid classifier in `predict_cluster.py`.

## Customer segments found

| Cluster | Income | Spending | Interpretation |
|---|---|---|---|
| 0 | High | High | Target customers — premium buyers |
| 1 | High | Low | Careful — high earners who don't spend |
| 2 | Low | Low | Sensible — budget-conscious |
| 3 | Low | High | Careless — spend beyond income |
| 4 | Average | Average | Standard customers |

## Author

**Rohan Neupane**

- GitHub: https://github.com/rohannp02y
- LinkedIn: https://www.linkedin.com/in/rohan-neupane

## License

MIT License
