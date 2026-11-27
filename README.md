# ⚡ Flipkart ML Engine — Storefront & Demand Forecasting

A full-stack Data & Machine Learning application built with **Python**, **SQLite**, **Scikit-Learn**, **XGBoost**, **Plotly**, and **Streamlit**.

This platform provides an end-to-end data pipeline from raw transaction ingestion to machine learning modeling and interactive customer & executive dashboards:
1. **ETL Pipeline**: Ingests and cleans Flipkart transaction data, normalizes timestamps, and structures data into SQLite.
2. **Recommendation Engine**: Content-based filtering using **TF-IDF Vectorization** and **Cosine Similarity** to compute category affinity and cross-category suggestions.
3. **Demand Forecasting**: Time-series regression using **XGBoost Regressor** trained on normalized daily sales with simulated **Big Billion Days (BBD)** promotional surges.
4. **Modern Flipkart-Inspired Web UI**: Dual-portal Streamlit app featuring a customer-facing Smart Storefront and an executive Admin Analytics portal.

---

## 📁 Repository Structure

```text
├── 1_etl.py                              # Data ingestion, cleaning, timestamp normalization & SQLite storage
├── 2_recommend_model.py                  # TF-IDF & Cosine Similarity recommendation engine
├── 3_forecast_model.py                   # XGBoost daily sales demand forecasting & BBD event engineering
├── app.py                                # Modern dark/Flipkart-inspired interactive Streamlit application
├── flipkartBBD_sales_data_cleaned.xlsx   # Cleaned Flipkart transaction dataset
├── flipkart_sales.db                     # SQLite database (fact_orders, dim_category_recommendations, fact_sales_forecast)
├── requirements.txt                      # Project Python dependencies
├── .gitignore                            # Standard git exclusions (venv, caches, etc.)
└── README.md                             # Project documentation and setup guide
```

---

## 🚀 Quick Start Guide

### 1. Prerequisites
- Python 3.10+ installed
- Git installed on your system

### 2. Setup Virtual Environment

#### On Windows (PowerShell / Command Prompt):
```powershell
# Create virtual environment
python -m venv venv

# Activate virtual environment
.\venv\Scripts\Activate.ps1
# Or in CMD:
.\venv\Scripts\activate.bat
```

#### On macOS / Linux:
```bash
# Create virtual environment
python3 -m venv venv

# Activate virtual environment
source venv/bin/activate
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

### 4. Run the ML Pipeline (Optional)
The pipeline will run automatically when you launch the app, but you can also execute the stages manually:
```bash
# 1. Ingest and prepare SQLite database
python 1_etl.py

# 2. Build category recommendation model
python 2_recommend_model.py

# 3. Train XGBoost demand forecast model
python 3_forecast_model.py
```

### 5. Launch the Streamlit App
```bash
streamlit run app.py
```
Open **[http://localhost:8501](http://localhost:8501)** in your browser.

---

## 🖥️ Application Features

### 🛍️ Storefront (Customer Portal)
- **Dynamic Category Selector & Filters**: Browse products by category, rating threshold, and customer region.
- **Product Cards**: Display formatted INR prices (`₹`), discount badges (`% OFF`), ratings (`★`), and category banners.
- **Interactive "Buy Now"**: Toast confirmation notifications on simulated purchase.
- **ML Recommendations**: Displays Top-3 recommended categories with relevance match %, average item price, rating, and one-click category switching.

### 📊 Admin Portal (Executive Telemetry & Forecasting)
- **Key Metrics Row**: Total historical revenue, total units sold, average discount given, and customer satisfaction rating.
- **Interactive Visualizations**: Plotly horizontal bar chart of Revenue by Category and Regional Distribution donut chart.
- **XGBoost 30-Day BBD Demand Forecast**:
  - Interactive toggle to **Simulate Big Billion Days Promo Surge**.
  - Plotly area chart showing predicted revenue with promotional markers.
  - Formatted 30-day forecast table with day of week and INR formatting.

---

## 📤 Step-by-Step Guide to Upload to GitHub

Follow these steps in your terminal to initialize git and push this project to GitHub:

### Step 1: Initialize Git Repository
```bash
git init
```

### Step 2: Add Files & Commit
```bash
git add .
git commit -m "feat: Initial commit of Flipkart ML Pipeline and Streamlit App"
```

### Step 3: Create a New GitHub Repository
1. Go to [GitHub.com](https://github.com/new).
2. Create a new repository (e.g., `flipkart-ml-engine` or `ecommerce-ml-pipeline`).
3. Leave "Initialize this repository with a README" **unchecked** (we already have one).

### Step 4: Link Remote & Push
```bash
# Rename branch to main
git branch -M main

# Add your GitHub remote URL (replace with your repo URL)
git remote add origin https://github.com/<YOUR-GITHUB-USERNAME>/<YOUR-REPOSITORY-NAME>.git

# Push to GitHub
git push -u origin main
```
