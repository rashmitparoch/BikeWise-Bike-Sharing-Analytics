
# 🚲 BikeWise – Bike Sharing Demand Analysis & Forecasting

## Project Overview

BikeWise is a data analytics and machine learning project that
analyzes bike-sharing rental patterns and predicts hourly rental
demand using historical data.

The project explores the relationship between rental demand,
time-related patterns, weather conditions and environmental factors.

It also provides an interactive Streamlit dashboard for exploring
data and generating demand estimates.

## Objectives

- Analyze historical bike-sharing rental patterns.
- Understand the influence of weather and time on demand.
- Perform data cleaning and exploratory data analysis.
- Engineer meaningful features for machine learning.
- Compare different regression models.
- Predict hourly bike rental demand.
- Present findings through an interactive dashboard.

## Technologies Used

- Python
- Pandas and NumPy
- Matplotlib / Plotly
- Scikit-learn
- Streamlit
- Jupyter Notebook

## Machine Learning Models

Three models were evaluated:

1. Baseline Regression
2. Linear Regression
3. Random Forest Regressor

Random Forest achieved the best performance on the
held-out test dataset.

## Model Performance

| Metric | Random Forest |
|---|---:|
| MAE | 85.49 |
| RMSE | 122.36 |
| R² Score | 0.68 |

The model performs well overall but tends to underestimate
demand during high-demand periods.

## Dashboard Features

- Overview: Key rental statistics and demand patterns.
- Demand Analysis: Hourly, weekday and monthly trends.
- Weather Insights: Weather and temperature relationships.
- Demand Prediction: Scenario-based hourly rental estimates.
- Model Performance: Model comparison and feature importance.

## Project Structure

```text
bike_sharing_project/
│
├── app.py
├── requirements.txt
├── README.md
├── .gitignore
│
├── data/
│   └── bikes_clean.csv
│
└── notebooks/
    ├── bike_analysis.ipynb
    └── models/
        └── bike_model.joblib
```

## How to Run Locally

### 1. Clone the repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
```

### 2. Open the project folder

```bash
cd bike_sharing_project
```

### 3. Create a virtual environment

```bash
python -m venv venv
```

### 4. Activate the environment

Windows:

```bash
venv\Scripts\activate
```

### 5. Install dependencies

```bash
pip install -r requirements.txt
```

### 6. Run the dashboard

```bash
streamlit run app.py
```

## Dataset

The project uses the Bike Sharing Dataset from the UCI
Machine Learning Repository.

Dataset:
https://archive.ics.uci.edu/dataset/275/bike+sharing+dataset

## Limitations

- Predictions depend on the input weather and calendar conditions.
- The model tends to underestimate unusually high demand.
- Predictions are estimates and not guaranteed actual rental counts.

## Author

B.Tech – Data Science Project
