import os
import sqlite3
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import importlib

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DB_PATH = os.path.join(BASE_DIR, 'flipkart_sales.db')


def build_recommendations(top_n=3, db_path=None):
    """
    Builds TF-IDF category profiles from Region & Payment Method patterns,
    computes pairwise Cosine Similarity, and persists top-N recommendations
    to SQLite table 'dim_category_recommendations'.
    """
    if db_path is None:
        db_path = DB_PATH

    # Ensure database exists; run ETL if not found
    if not os.path.exists(db_path):
        print(f"[2_recommend_model] Database not found at '{db_path}'. Running ETL pipeline first...")
        etl_mod = importlib.import_module('1_etl')
        etl_mod.run_etl(db_path=db_path)

    # 1. Load Order Data from SQLite
    conn = sqlite3.connect(db_path)
    query = "SELECT [Product Category], Region, [Payment Method] FROM fact_orders"

    try:
        df = pd.read_sql(query, conn)
    except Exception as e:
        print(f"[2_recommend_model] Query failed ({e}). Re-running ETL pipeline...")
        conn.close()
        etl_mod = importlib.import_module('1_etl')
        etl_mod.run_etl(db_path=db_path)
        conn = sqlite3.connect(db_path)
        df = pd.read_sql(query, conn)
    finally:
        conn.close()

    # 2. Build text profile per Product Category
    df_profile = df.drop_duplicates().copy()
    df_profile['profile'] = (
        df_profile['Product Category'].astype(str) + " " +
        df_profile['Region'].astype(str) + " " +
        df_profile['Payment Method'].astype(str)
    )

    cat_df = df_profile.groupby('Product Category')['profile'].apply(lambda x: " ".join(x)).reset_index()

    # 3. Compute TF-IDF & Cosine Similarity Matrix
    vectorizer = TfidfVectorizer()
    tfidf_matrix = vectorizer.fit_transform(cat_df['profile'])
    sim_matrix = cosine_similarity(tfidf_matrix, tfidf_matrix)

    # 4. Extract Top-N Recommendations for Every Category
    rec_rows = []
    for idx, row in cat_df.iterrows():
        source_cat = row['Product Category']
        sim_scores = sorted(list(enumerate(sim_matrix[idx])), key=lambda x: x[1], reverse=True)
        top_matches = [i for i in sim_scores if i[0] != idx][:top_n]

        for rank, (match_idx, score) in enumerate(top_matches, start=1):
            rec_rows.append({
                'Source_Category': source_cat,
                'Recommended_Category': cat_df['Product Category'].iloc[match_idx],
                'Similarity_Score': round(float(score), 4),
                'Rank': rank
            })

    rec_df = pd.DataFrame(rec_rows)

    # 5. Save to SQLite
    conn = sqlite3.connect(db_path)
    rec_df.to_sql('dim_category_recommendations', conn, if_exists='replace', index=False)
    conn.close()

    print("[2_recommend_model] --- Category Recommendations Saved to SQLite ---")
    print(rec_df.head(9))
    return rec_df


if __name__ == '__main__':
    build_recommendations()
