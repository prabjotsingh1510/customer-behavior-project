# Customer Intelligence Platform

A production-grade, end-to-end Data Science application that provides automated customer behavior analytics, segmentation, predictive modeling, and business insights.

## Project Overview
This project transforms a raw customer shopping behavior dataset into an interactive SaaS-like platform. It simulates real-world data science workflows, from feature engineering to machine learning to interactive dashboards.

## Features
- **Data Engineering Pipeline**: Automated preprocessing, missing value handling, and feature generation.
- **Interactive Dashboard**: Built with Streamlit, providing rich, interactive Plotly visualizations.
- **Exploratory Data Analysis (EDA)**: Automatic summaries and charting of demographics and purchase patterns.
- **Machine Learning**: 
  - K-Means Clustering for Customer Segmentation.
  - XGBoost/Random Forest models for predicting future purchase probabilities.
- **Explainable AI**: SHAP integration to explain *why* a customer received a specific prediction score.
- **REST API**: A FastAPI backend providing programmatic access to predictions and automated insights.
- **Synthetic Data Generator**: Create up to 50k rows of realistic test data on the fly.

## System Architecture

```text
customer-behavior-analysis/
├── data/
│   └── raw/              # Stores the initial CSV dataset
├── notebooks/            # Original Jupyter notebooks
├── src/
│   ├── data_pipeline/    # Preprocessing & Feature Engineering modules
│   └── models/           # Training scripts & inference classes
├── analytics/            # SQL-to-Pandas analytics & RFM Segmentation modules
├── api/                  # FastAPI endpoints
├── dashboard/            # Streamlit multi-page application
├── utils/                # Helper tools like the synthetic data generator
├── models/               # Saved Joblib artifacts (generated at runtime)
└── requirements.txt      # Project dependencies
```

## Setup & Local Development

1. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

2. **Generate synthetic data** (or place your own `customer_shopping_behavior.csv` in `data/raw/`):
   ```bash
   python utils/dataset_generator.py --rows 10000
   ```

3. **Train the Machine Learning Models**:
   ```bash
   python src/models/train_clustering.py
   python src/models/train_prediction.py
   ```

4. **Run the Dashboard**:
   ```bash
   streamlit run dashboard/app.py
   ```

5. **Run the REST API** (optional, in a separate terminal):
   ```bash
   uvicorn api.main:app --host 0.0.0.0 --port 8000
   ```
   *View API documentation at `http://localhost:8000/docs`.*

## Deployment

This app is ready to deploy to Render, Streamlit Community Cloud, or Heroku.

**For Streamlit Cloud:**
1. Push this repository to GitHub.
2. Sign in to [share.streamlit.io](https://share.streamlit.io).
3. Click "New App", select this repository, and set the Main file path to `dashboard/app.py`.
4. Deploy!

*Note for production deployments: Ensure you upload your model `.joblib` files to the repository using Git LFS, or train them as part of a CI/CD build step.*

---

**Live Demo:** [Placeholder for Live Link]
