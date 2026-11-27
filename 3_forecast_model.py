import os
import sqlite3
import pandas as pd
from xgboost import XGBRegressor
from sklearn.metrics import mean_absolute_error, root_mean_squared_error
import importlib

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DB_PATH = os.path.join(BASE_DIR, 'flipkart_sales.db')


def train_and_forecast(simulate_bbd=False, db_path=None):
    """
    Trains an XGBoost Regressor on daily aggregated sales data,
    evaluates validation metrics (MAE & RMSE), generates a 30-day demand forecast,
    and stores results in SQLite table 'fact_sales_forecast'.
    """
    if db_path is None:
        db_path = DB_PATH

    # Ensure database exists; run ETL if not found
    if not os.path.exists(db_path):
        print(f"[3_forecast_model] Database not found at '{db_path}'. Running ETL pipeline first...")
        etl_mod = importlib.import_module('1_etl')
        etl_mod.run_etl(db_path=db_path)

    # 1. Connect to SQLite & Load Cleaned Data
    conn = sqlite3.connect(db_path)
    query = """
        SELECT [Order Date], [Sales Amount], [Quantity Sold], 
               Month, Day, DayOfWeek, Is_Weekend 
        FROM fact_orders
    """
    try:
        df = pd.read_sql(query, conn)
    except Exception as e:
        print(f"[3_forecast_model] Query failed ({e}). Re-running ETL pipeline...")
        conn.close()
        etl_mod = importlib.import_module('1_etl')
        etl_mod.run_etl(db_path=db_path)
        conn = sqlite3.connect(db_path)
        df = pd.read_sql(query, conn)
    finally:
        conn.close()

    # 2. Normalize Order Date to daily granularity (midnight)
    df['Order Date'] = pd.to_datetime(df['Order Date']).dt.normalize()

    # 3. Aggregate Orders into Daily Total Sales
    daily_sales = df.groupby('Order Date').agg({
        'Sales Amount': 'sum',
        'Quantity Sold': 'sum',
        'Month': 'first',
        'Day': 'first',
        'DayOfWeek': 'first',
        'Is_Weekend': 'first'
    }).reset_index().sort_values('Order Date')

    # 4. Feature Engineering: Historical Big Billion Days (BBD) Event Flag (Oct 1–15)
    daily_sales['Is_BBD_Event'] = (
        (daily_sales['Month'] == 10) & (daily_sales['Day'].between(1, 15))
    ).astype(int)

    # 5. Prepare Features (X) & Target (y)
    features = ['Month', 'Day', 'DayOfWeek', 'Is_Weekend', 'Is_BBD_Event']
    X = daily_sales[features]
    y = daily_sales['Sales Amount']

    # Train-Test Split (Last 20% of dates used for validation)
    split_idx = int(len(daily_sales) * 0.8)
    X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
    y_train, y_test = y.iloc[:split_idx], y.iloc[split_idx:]

    # 6. Train XGBoost Regressor Model
    model = XGBRegressor(
        n_estimators=100,
        learning_rate=0.05,
        max_depth=4,
        random_state=42
    )
    model.fit(X_train, y_train)

    # Evaluate Model Accuracy
    preds = model.predict(X_test)
    mae = mean_absolute_error(y_test, preds)
    rmse = root_mean_squared_error(y_test, preds)
    print(f"[3_forecast_model] Model Validation -> MAE: ₹{mae:,.2f} | RMSE: ₹{rmse:,.2f}\n")

    # 7. Retrain on Full Dataset & Forecast Next 30 Days
    model.fit(X, y)
    last_date = daily_sales['Order Date'].max()
    future_dates = pd.date_range(start=last_date + pd.Timedelta(days=1), periods=30, freq='D')

    future_df = pd.DataFrame({'Order Date': future_dates})
    future_df['Order Date'] = future_df['Order Date'].dt.normalize()
    future_df['Month'] = future_df['Order Date'].dt.month
    future_df['Day'] = future_df['Order Date'].dt.day
    future_df['DayOfWeek'] = future_df['Order Date'].dt.dayofweek
    future_df['Is_Weekend'] = future_df['DayOfWeek'].isin([5, 6]).astype(int)

    # Apply BBD Simulation flag if requested (promotional surge on first 15 days or Oct 1-15)
    if simulate_bbd:
        future_df['Is_BBD_Event'] = [1 if i < 15 else 0 for i in range(len(future_df))]
    else:
        future_df['Is_BBD_Event'] = (
            (future_df['Month'] == 10) & (future_df['Day'].between(1, 15))
        ).astype(int)

    future_df['Forecasted_Sales'] = model.predict(future_df[features])

    # Convert Order Date to YYYY-MM-DD string for clean SQL display
    future_df['Order Date'] = future_df['Order Date'].dt.strftime('%Y-%m-%d')

    # 8. Save Forecast Results Back to SQLite for Dashboard
    conn = sqlite3.connect(db_path)
    future_df.to_sql('fact_sales_forecast', conn, if_exists='replace', index=False)
    conn.close()

    print("[3_forecast_model] --- Next 10 Days Sales Forecast Saved to SQLite ---")
    print(future_df[['Order Date', 'DayOfWeek', 'Is_BBD_Event', 'Forecasted_Sales']].head(10))
    return model, future_df, mae, rmse


if __name__ == '__main__':
    train_and_forecast()
