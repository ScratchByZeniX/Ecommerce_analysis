import os
import sqlite3
import pandas as pd

# Define paths relative to the current script directory
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_EXCEL_PATH = os.path.join(BASE_DIR, 'flipkartBBD_sales_data_cleaned.xlsx')
DB_PATH = os.path.join(BASE_DIR, 'flipkart_sales.db')


def run_etl(excel_path=None, db_path=None):
    """
    Loads Flipkart sales data from Excel, filters invalid/corrupted records,
    normalizes timestamps to daily granularity (midnight), engineers calendar
    features, and stores into SQLite table 'fact_orders'.
    """
    if excel_path is None:
        excel_path = DEFAULT_EXCEL_PATH
        if not os.path.exists(excel_path):
            candidates = [
                os.path.join(BASE_DIR, 'flipkartBBD_sales_data_cleaned (1).xlsx'),
                os.path.join(BASE_DIR, 'flipkartBBD_sales_data.xlsx'),
            ]
            for cand in candidates:
                if os.path.exists(cand):
                    excel_path = cand
                    break

    if db_path is None:
        db_path = DB_PATH

    print(f"[1_etl] Loading dataset from: {excel_path}")
    df = pd.read_excel(excel_path)

    # 1. Clean corrupted rows (drop missing Order Date and extreme discount anomaly)
    df_clean = df.dropna(subset=['Order Date']).copy()
    if 'Discount (%)' in df_clean.columns:
        df_clean = df_clean[df_clean['Discount (%)'] != 9838].copy()

    # 2. Normalize timestamps to daily granularity (midnight)
    df_clean['Order Date'] = pd.to_datetime(df_clean['Order Date']).dt.normalize()

    # 3. Calendar feature engineering
    df_clean['Year'] = df_clean['Order Date'].dt.year
    df_clean['Month'] = df_clean['Order Date'].dt.month
    df_clean['Day'] = df_clean['Order Date'].dt.day
    df_clean['DayOfWeek'] = df_clean['Order Date'].dt.dayofweek
    df_clean['Is_Weekend'] = df_clean['DayOfWeek'].isin([5, 6]).astype(int)

    # Format Order Date as YYYY-MM-DD for consistent SQL query matching
    df_clean['Order Date'] = df_clean['Order Date'].dt.strftime('%Y-%m-%d')

    # 4. Store in SQLite Database
    conn = sqlite3.connect(db_path)
    df_clean.to_sql('fact_orders', conn, if_exists='replace', index=False)
    conn.close()

    print(f"[1_etl] ETL Complete: Loaded {len(df_clean)} cleaned records into SQLite database ('{os.path.basename(db_path)}').")
    return df_clean


if __name__ == '__main__':
    run_etl()
