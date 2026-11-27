import os
import sys
import sqlite3
import importlib
import pandas as pd
import numpy as np
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Page configuration
st.set_page_config(
    page_title="Flipkart ML Engine | Storefront & Analytics",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded"
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DB_PATH = os.path.join(BASE_DIR, "flipkart_sales.db")

# ---------------------------------------------------------
# Custom Modern Dark & Flipkart-Inspired CSS
# ---------------------------------------------------------
CUSTOM_CSS = """
<style>
/* Global Dark Background & Fonts */
.stApp {
    background-color: #0d1117;
    color: #e6edf3;
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
}

/* Sidebar Styling */
[data-testid="stSidebar"] {
    background-color: #161b22;
    border-right: 1px solid #30363d;
}

/* Card Styles */
.fk-card {
    background: #161b22;
    border: 1px solid #30363d;
    border-radius: 12px;
    padding: 18px;
    margin-bottom: 16px;
    box-shadow: 0 4px 14px rgba(0, 0, 0, 0.35);
    transition: transform 0.2s ease, border-color 0.2s ease;
}
.fk-card:hover {
    border-color: #2874F0;
    transform: translateY(-2px);
}

/* KPI Badges & Metrics */
.kpi-container {
    background: linear-gradient(135deg, #1c2128 0%, #161b22 100%);
    border: 1px solid #30363d;
    border-radius: 12px;
    padding: 16px;
    text-align: left;
    position: relative;
    overflow: hidden;
}
.kpi-container::before {
    content: "";
    position: absolute;
    top: 0; left: 0; width: 4px; height: 100%;
}
.kpi-blue::before { background: #2874F0; }
.kpi-amber::before { background: #FF9F00; }
.kpi-green::before { background: #00C853; }
.kpi-purple::before { background: #8e44ad; }

.kpi-title {
    color: #8b949e;
    font-size: 0.82rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.5px;
    margin-bottom: 6px;
}
.kpi-value {
    color: #ffffff;
    font-size: 1.65rem;
    font-weight: 700;
}
.kpi-sub {
    color: #2874F0;
    font-size: 0.78rem;
    font-weight: 500;
    margin-top: 4px;
}

/* Product Cards */
.product-card {
    background: #161b22;
    border: 1px solid #30363d;
    border-radius: 12px;
    padding: 16px;
    margin-bottom: 16px;
    height: 100%;
    display: flex;
    flex-direction: column;
    justify-content: space-between;
    transition: all 0.25s ease-in-out;
}
.product-card:hover {
    border-color: #2874F0;
    box-shadow: 0 6px 20px rgba(40, 116, 240, 0.2);
    transform: translateY(-3px);
}
.product-banner {
    background: linear-gradient(135deg, #1f242c 0%, #2a313d 100%);
    border-radius: 8px;
    padding: 24px 10px;
    text-align: center;
    font-size: 2.4rem;
    margin-bottom: 12px;
}
.product-title {
    font-size: 0.95rem;
    font-weight: 600;
    color: #f0f6fc;
    margin-bottom: 4px;
    line-height: 1.3;
}
.product-category-tag {
    font-size: 0.75rem;
    color: #8b949e;
    margin-bottom: 8px;
}
.product-price {
    font-size: 1.25rem;
    font-weight: 700;
    color: #ffffff;
}
.discount-badge {
    background-color: #ff9f00;
    color: #000000;
    font-size: 0.75rem;
    font-weight: 700;
    padding: 2px 7px;
    border-radius: 4px;
    margin-left: 6px;
    display: inline-block;
}
.rating-pill {
    background: #238636;
    color: #ffffff;
    font-size: 0.78rem;
    font-weight: 700;
    padding: 2px 6px;
    border-radius: 4px;
    display: inline-flex;
    align-items: center;
    gap: 3px;
}

/* Category Recommendation Card */
.rec-card {
    background: linear-gradient(145deg, #161b22, #1c2128);
    border: 1px solid #30363d;
    border-radius: 12px;
    padding: 16px;
    transition: all 0.2s;
    height: 100%;
}
.rec-card:hover {
    border-color: #ff9f00;
    box-shadow: 0 4px 16px rgba(255, 159, 0, 0.15);
}
.rec-match-pill {
    background: rgba(40, 116, 240, 0.18);
    color: #58a6ff;
    border: 1px solid rgba(40, 116, 240, 0.35);
    font-size: 0.75rem;
    font-weight: 600;
    padding: 3px 8px;
    border-radius: 20px;
    display: inline-block;
    margin-bottom: 8px;
}

/* Status Badge */
.status-badge {
    background: rgba(46, 160, 67, 0.15);
    color: #3fb950;
    border: 1px solid rgba(46, 160, 67, 0.3);
    border-radius: 20px;
    padding: 4px 10px;
    font-size: 0.78rem;
    font-weight: 600;
    display: inline-flex;
    align-items: center;
    gap: 6px;
}
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


# ---------------------------------------------------------
# Pipeline Trigger & Fallback Management
# ---------------------------------------------------------
def trigger_pipeline():
    """Executes the full pipeline (1_etl -> 2_recommend -> 3_forecast)."""
    try:
        sys.path.insert(0, BASE_DIR)
        etl_mod = importlib.import_module("1_etl")
        rec_mod = importlib.import_module("2_recommend_model")
        fc_mod = importlib.import_module("3_forecast_model")

        etl_mod.run_etl()
        rec_mod.build_recommendations()
        fc_mod.train_and_forecast()
        st.cache_data.clear()
        return True, "Pipeline executed successfully."
    except Exception as e:
        return False, str(e)


@st.cache_data(ttl=600)
def load_data():
    """Loads fact_orders, dim_category_recommendations, and fact_sales_forecast from flipkart_sales.db."""
    if not os.path.exists(DB_PATH):
        trigger_pipeline()

    conn = sqlite3.connect(DB_PATH)
    try:
        # 1. Fact Orders
        try:
            df_orders = pd.read_sql("SELECT * FROM fact_orders", conn)
        except Exception:
            conn.close()
            trigger_pipeline()
            conn = sqlite3.connect(DB_PATH)
            df_orders = pd.read_sql("SELECT * FROM fact_orders", conn)

        # 2. Recommendations
        try:
            df_rec = pd.read_sql("SELECT * FROM dim_category_recommendations", conn)
        except Exception:
            sys.path.insert(0, BASE_DIR)
            rec_mod = importlib.import_module("2_recommend_model")
            df_rec = rec_mod.build_recommendations()

        # 3. Forecast
        try:
            df_forecast = pd.read_sql("SELECT * FROM fact_sales_forecast", conn)
        except Exception:
            sys.path.insert(0, BASE_DIR)
            fc_mod = importlib.import_module("3_forecast_model")
            _, df_forecast, _, _ = fc_mod.train_and_forecast()

    finally:
        conn.close()

    return df_orders, df_rec, df_forecast


# Ensure data is loaded
df_orders, df_rec, df_forecast = load_data()


# ---------------------------------------------------------
# Dynamic Category Helpers & Product Catalog Simulation
# ---------------------------------------------------------
CATEGORY_ICONS = {
    "Beauty & Health": "💄",
    "Books": "📚",
    "Electronics": "💻",
    "Fashion": "👗",
    "Grocery": "🛒",
    "Home Decor": "🛋️",
    "Toys & Baby": "🧸"
}

CATEGORY_SAMPLE_TITLES = {
    "Beauty & Health": [
        "Advanced Vitamin C Radiant Skin Serum",
        "Herbal Anti-Hairfall Conditioning Shampoo",
        "Organic Aloe Vera Hydrating Gel",
        "Premium Essential Oil Aromatherapy Pack"
    ],
    "Books": [
        "Atomic Habits & Daily Mastery (Special Edition)",
        "The Psychology of Money & Financial Freedom",
        "Data Science & Machine Learning from Scratch",
        "Deep Work: Rules for Focused Success"
    ],
    "Electronics": [
        "Noise-Canceling Wireless ANC Headphones",
        "Ultra HD 4K 144Hz IPS Gaming Monitor",
        "Fast-Charge 20000mAh Magnetic Power Bank",
        "Ergonomic RGB Mechanical Keyboard (Blue Switch)"
    ],
    "Fashion": [
        "Slim-Fit Breathable Casual Oxford Shirt",
        "Premium Stretch Indigo Denim Jeans",
        "Water-Resistant All-Weather Windbreaker",
        "Classic Leather Chronograph Analog Watch"
    ],
    "Grocery": [
        "Organic Cold-Pressed Extra Virgin Olive Oil",
        "California Jumbo Almonds & Walnuts Pack (1kg)",
        "Single-Estate Kashmiri Green Tea Leaves",
        "Pure Raw Forest Honey (Unpasteurized)"
    ],
    "Home Decor": [
        "Handcrafted Macrame Boho Wall Hanging",
        "Warm Glow Nordic Bedside Table Lamp",
        "Velvet Plush Decorative Accent Cushion Set",
        "Minimalist Ceramic Abstract Flower Vase"
    ],
    "Toys & Baby": [
        "STEM Robotic Educational Building Blocks",
        "Super-Soft Organic Cotton Plush Teddy",
        "Safe Non-Toxic Wooden Shape Sorter",
        "Magnetic Tiles 3D Architectural Set"
    ]
}


def get_product_title(category, order_id):
    """Generates a realistic e-commerce product title deterministically from Order ID and Category."""
    titles = CATEGORY_SAMPLE_TITLES.get(category, ["High Quality E-Commerce Item"])
    try:
        num = int("".join([c for c in str(order_id) if c.isdigit()]) or 0)
        return titles[num % len(titles)]
    except Exception:
        return titles[0]


# ---------------------------------------------------------
# Sidebar
# ---------------------------------------------------------
with st.sidebar:
    st.markdown("""
        <div style="display:flex; align-items:center; gap:10px; margin-bottom:12px;">
            <div style="background:#2874F0; width:38px; height:38px; border-radius:8px; display:flex; align-items:center; justify-content:center; font-size:1.3rem;">⚡</div>
            <div>
                <h3 style="margin:0; font-size:1.15rem; color:#ffffff; font-weight:700;">Flipkart ML Engine</h3>
                <span style="font-size:0.75rem; color:#8b949e;">Intelligence & Storefront</span>
            </div>
        </div>
    """, unsafe_allow_html=True)

    st.markdown('<div class="status-badge">🟢 Connected: SQLite (flipkart_sales.db)</div>', unsafe_allow_html=True)
    st.write("")

    nav_selection = st.radio(
        "Navigation Portal",
        ["🛍️ Storefront (Recommendations)", "📊 Admin Portal (BBD Forecast & KPIs)"],
        index=0
    )

    st.divider()

    st.subheader("Data Summary")
    st.markdown(f"""
        - **Total Clean Orders:** `{len(df_orders):,}`
        - **Active Categories:** `{df_orders['Product Category'].nunique()}`
        - **Forecast Horizon:** `30 Days`
        - **Event Model:** `XGBoost Regressor`
    """)

    st.divider()

    if st.button("🔄 Re-run ML Pipeline", use_container_width=True, type="secondary"):
        with st.spinner("Rebuilding ETL, Recommendations, and Demand Forecast..."):
            success, msg = trigger_pipeline()
            if success:
                st.success("ML Pipeline refreshed successfully!")
                st.rerun()
            else:
                st.error(f"Pipeline error: {msg}")


# ---------------------------------------------------------
# VIEW 1: SMART STOREFRONT (CUSTOMER VIEW)
# ---------------------------------------------------------
if nav_selection == "🛍️ Storefront (Recommendations)":
    st.markdown("""
        <div style="margin-bottom: 20px;">
            <h1 style="color:#ffffff; font-size:1.85rem; font-weight:700; margin-bottom:4px;">
                Flipkart Smart Storefront
            </h1>
            <p style="color:#8b949e; font-size:0.92rem; margin:0;">
                Personalized customer shopping experience powered by real-time order history and Content-Based Filtering.
            </p>
        </div>
    """, unsafe_allow_html=True)

    # Filter Controls
    cat_list = sorted(df_orders['Product Category'].dropna().unique().tolist())
    
    # Check if a category switch was requested via recommendation button
    if "selected_category" not in st.session_state:
        st.session_state.selected_category = cat_list[0] if cat_list else "Electronics"

    col_cat, col_region, col_rating = st.columns([2, 1.5, 1.5])
    with col_cat:
        selected_cat = st.selectbox(
            "Select Product Category",
            cat_list,
            index=cat_list.index(st.session_state.selected_category) if st.session_state.selected_category in cat_list else 0,
            key="cat_selector"
        )
        st.session_state.selected_category = selected_cat

    with col_region:
        all_regions = sorted(df_orders['Region'].dropna().unique().tolist())
        selected_regions = st.multiselect("Filter by Region (Optional)", all_regions, default=all_regions)

    with col_rating:
        min_rating = st.slider("Min Customer Rating", min_value=1.0, max_value=5.0, value=3.0, step=0.5)

    # Filter dataset
    filtered_orders = df_orders[
        (df_orders['Product Category'] == selected_cat) &
        (df_orders['Region'].isin(selected_regions)) &
        (df_orders['Customer Rating'] >= min_rating)
    ]

    st.write("")
    cat_icon = CATEGORY_ICONS.get(selected_cat, "📦")
    st.markdown(f"""
        <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:12px;">
            <h3 style="color:#ffffff; font-size:1.25rem; font-weight:600; margin:0;">
                {cat_icon} Trending in {selected_cat} ({len(filtered_orders)} Available)
            </h3>
            <span style="color:#8b949e; font-size:0.85rem;">Showing top recommendations</span>
        </div>
    """, unsafe_allow_html=True)

    # 4-Column Product Grid
    if filtered_orders.empty:
        st.info("No products match the selected filters. Please adjust the region or rating filter.")
    else:
        # Display top 8 products in 4 columns
        display_products = filtered_orders.head(8).reset_index(drop=True)
        cols = st.columns(4)

        for i, row in display_products.iterrows():
            col_idx = i % 4
            with cols[col_idx]:
                order_id = str(row['Order ID'])
                price = float(row['Sales Amount'])
                discount = int(row['Discount (%)'])
                rating = float(row['Customer Rating'])
                region = str(row['Region'])
                title = get_product_title(selected_cat, order_id)

                st.markdown(f"""
                    <div class="product-card">
                        <div>
                            <div class="product-banner">{cat_icon}</div>
                            <div class="product-title">{title}</div>
                            <div class="product-category-tag">{selected_cat} • {region}</div>
                            <div style="display:flex; align-items:center; gap:6px; margin: 8px 0;">
                                <span class="rating-pill">★ {rating:.1f}</span>
                                <span style="font-size:0.75rem; color:#8b949e;">{order_id}</span>
                            </div>
                        </div>
                        <div style="margin-top:10px;">
                            <div style="display:flex; align-items:baseline; margin-bottom:10px;">
                                <span class="product-price">₹{price:,.2f}</span>
                                <span class="discount-badge">{discount}% OFF</span>
                            </div>
                        </div>
                    </div>
                """, unsafe_allow_html=True)

                if st.button("⚡ Buy Now", key=f"buy_{order_id}_{i}", use_container_width=True, type="primary"):
                    st.toast(f"🎉 Order placed successfully for {order_id} ({title})!", icon="🛍️")

    st.write("")
    st.divider()

    # -----------------------------------------------------
    # Recommended Categories For You (ML Powered)
    # -----------------------------------------------------
    st.markdown("""
        <div style="margin-bottom: 14px;">
            <h3 style="color:#ffffff; font-size:1.3rem; font-weight:700; margin-bottom:4px;">
                🎯 Recommended Categories For You (ML Powered)
            </h3>
            <p style="color:#8b949e; font-size:0.88rem; margin:0;">
                Calculated using TF-IDF profiles across consumer regional demand & payment preference patterns with Cosine Similarity.
            </p>
        </div>
    """, unsafe_allow_html=True)

    # Get ML Recommendations for the active category
    sub_rec = df_rec[df_rec['Source_Category'] == selected_cat].sort_values('Rank').head(3)

    # Fallback calculation if database record missing
    if sub_rec.empty:
        df_profile = df_orders.drop_duplicates().copy()
        df_profile['profile'] = (
            df_profile['Product Category'].astype(str) + " " +
            df_profile['Region'].astype(str) + " " +
            df_profile['Payment Method'].astype(str)
        )
        cat_df = df_profile.groupby('Product Category')['profile'].apply(lambda x: " ".join(x)).reset_index()
        vec = TfidfVectorizer()
        tf = vec.fit_transform(cat_df['profile'])
        sim = cosine_similarity(tf, tf)
        if selected_cat in cat_df['Product Category'].values:
            idx = cat_df[cat_df['Product Category'] == selected_cat].index[0]
            scores = sorted(list(enumerate(sim[idx])), key=lambda x: x[1], reverse=True)
            top_m = [item for item in scores if item[0] != idx][:3]
            sub_rec = pd.DataFrame([
                {
                    'Source_Category': selected_cat,
                    'Recommended_Category': cat_df['Product Category'].iloc[m_idx],
                    'Similarity_Score': round(float(score), 4),
                    'Rank': r
                }
                for r, (m_idx, score) in enumerate(top_m, start=1)
            ])

    rec_cols = st.columns(3)
    for idx, r_row in sub_rec.reset_index(drop=True).iterrows():
        rec_cat = str(r_row['Recommended_Category'])
        score = float(r_row['Similarity_Score'])
        match_pct = score * 100
        rec_icon = CATEGORY_ICONS.get(rec_cat, "📦")

        # Compute category statistics from fact_orders
        cat_orders = df_orders[df_orders['Product Category'] == rec_cat]
        avg_price = cat_orders['Sales Amount'].mean() if not cat_orders.empty else 0.0
        avg_rating = cat_orders['Customer Rating'].mean() if not cat_orders.empty else 4.5
        item_count = len(cat_orders)

        with rec_cols[idx]:
            st.markdown(f"""
                <div class="rec-card">
                    <span class="rec-match-pill">✨ {match_pct:.1f}% Match Relevance</span>
                    <div style="font-size:2.2rem; margin:6px 0;">{rec_icon}</div>
                    <h4 style="color:#ffffff; font-size:1.15rem; font-weight:700; margin:0 0 6px 0;">
                        {rec_cat}
                    </h4>
                    <div style="color:#8b949e; font-size:0.85rem; margin-bottom:12px;">
                        Frequent co-purchases with {selected_cat}
                    </div>
                    <div style="background:#0d1117; border-radius:8px; padding:10px; margin-bottom:12px; font-size:0.85rem;">
                        <div style="display:flex; justify-content:space-between; margin-bottom:4px;">
                            <span style="color:#8b949e;">Average Item Price:</span>
                            <span style="color:#ffffff; font-weight:600;">₹{avg_price:,.2f}</span>
                        </div>
                        <div style="display:flex; justify-content:space-between;">
                            <span style="color:#8b949e;">Avg Rating:</span>
                            <span style="color:#238636; font-weight:700;">★ {avg_rating:.2f} ({item_count} orders)</span>
                        </div>
                    </div>
                </div>
            """, unsafe_allow_html=True)

            if st.button(f"Explore {rec_cat} ➔", key=f"switch_cat_{rec_cat}", use_container_width=True):
                st.session_state.selected_category = rec_cat
                st.rerun()


# ---------------------------------------------------------
# VIEW 2: ADMIN ANALYTICS & BBD SALES FORECAST
# ---------------------------------------------------------
else:
    st.markdown("""
        <div style="margin-bottom: 20px;">
            <h1 style="color:#ffffff; font-size:1.85rem; font-weight:700; margin-bottom:4px;">
                Admin Executive Analytics & BBD Demand Forecast
            </h1>
            <p style="color:#8b949e; font-size:0.92rem; margin:0;">
                Executive telemetry, historical category performance, and 30-day Big Billion Days promotional surge forecasting.
            </p>
        </div>
    """, unsafe_allow_html=True)

    # 1. Top KPI Row (4 Styled Cards)
    total_rev = df_orders['Sales Amount'].sum()
    total_units = df_orders['Quantity Sold'].sum()
    avg_discount = df_orders['Discount (%)'].mean()
    avg_rating = df_orders['Customer Rating'].mean()

    kpi1, kpi2, kpi3, kpi4 = st.columns(4)
    with kpi1:
        st.markdown(f"""
            <div class="kpi-container kpi-green">
                <div class="kpi-title">Total Historical Revenue</div>
                <div class="kpi-value">₹{total_rev:,.2f}</div>
                <div class="kpi-sub">Across 1,000 verified orders</div>
            </div>
        """, unsafe_allow_html=True)
    with kpi2:
        st.markdown(f"""
            <div class="kpi-container kpi-blue">
                <div class="kpi-title">Total Units Sold</div>
                <div class="kpi-value">{total_units:,.0f}</div>
                <div class="kpi-sub">Cleaned inventory sales</div>
            </div>
        """, unsafe_allow_html=True)
    with kpi3:
        st.markdown(f"""
            <div class="kpi-container kpi-amber">
                <div class="kpi-title">Avg Discount Given</div>
                <div class="kpi-value">{avg_discount:.1f}%</div>
                <div class="kpi-sub">Promotional margin allocation</div>
            </div>
        """, unsafe_allow_html=True)
    with kpi4:
        st.markdown(f"""
            <div class="kpi-container kpi-purple">
                <div class="kpi-title">Customer Satisfaction</div>
                <div class="kpi-value">★ {avg_rating:.2f} / 5.0</div>
                <div class="kpi-sub">High customer retention score</div>
            </div>
        """, unsafe_allow_html=True)

    st.write("")
    st.write("")

    # 2. Visual Analytics Row (2 Plotly Charts)
    ch_col1, ch_col2 = st.columns(2)

    with ch_col1:
        st.markdown("<h4 style='color:#ffffff; font-size:1.05rem; font-weight:600;'>Revenue by Product Category</h4>", unsafe_allow_html=True)
        cat_rev = df_orders.groupby('Product Category')['Sales Amount'].sum().reset_index().sort_values('Sales Amount', ascending=True)

        fig_cat = px.bar(
            cat_rev,
            x='Sales Amount',
            y='Product Category',
            orientation='h',
            text='Sales Amount',
            color='Sales Amount',
            color_continuous_scale=[[0, '#1f4a99'], [1, '#2874F0']]
        )
        fig_cat.update_traces(
            texttemplate='₹%{text:,.0f}',
            textposition='inside',
            hovertemplate='<b>%{y}</b><br>Revenue: ₹%{x:,.2f}<extra></extra>'
        )
        fig_cat.update_layout(
            template='plotly_dark',
            paper_bgcolor='rgba(0,0,0,0)',
            plot_bgcolor='rgba(0,0,0,0)',
            xaxis=dict(showgrid=True, gridcolor='#2a313d', title='Revenue (₹)'),
            yaxis=dict(title=None),
            coloraxis_showscale=False,
            margin=dict(l=10, r=10, t=10, b=10),
            height=320
        )
        st.plotly_chart(fig_cat, use_container_width=True)

    with ch_col2:
        st.markdown("<h4 style='color:#ffffff; font-size:1.05rem; font-weight:600;'>Order Distribution by Region</h4>", unsafe_allow_html=True)
        region_df = df_orders.groupby('Region').agg({'Sales Amount': 'sum', 'Order ID': 'count'}).reset_index()

        fig_reg = px.pie(
            region_df,
            names='Region',
            values='Sales Amount',
            hole=0.48,
            color_discrete_sequence=['#2874F0', '#FF9F00', '#00C853', '#8e44ad', '#00b4d8']
        )
        fig_reg.update_traces(
            textposition='inside',
            textinfo='percent+label',
            hovertemplate='<b>%{label}</b><br>Revenue: ₹%{value:,.2f}<extra></extra>'
        )
        fig_reg.update_layout(
            template='plotly_dark',
            paper_bgcolor='rgba(0,0,0,0)',
            plot_bgcolor='rgba(0,0,0,0)',
            margin=dict(l=10, r=10, t=10, b=10),
            height=320,
            showlegend=False
        )
        st.plotly_chart(fig_reg, use_container_width=True)

    st.write("")
    st.divider()

    # 3. XGBoost 30-Day BBD Demand Forecast Section
    st.markdown("""
        <div style="margin-bottom: 12px;">
            <h3 style="color:#ffffff; font-size:1.35rem; font-weight:700; margin-bottom:4px;">
                📈 XGBoost 30-Day Demand Forecast (Big Billion Days Simulation)
            </h3>
            <p style="color:#8b949e; font-size:0.88rem; margin:0;">
                Trained on normalized daily aggregations with engineered promo surge flags (Oct 1–15 BBD Spike).
            </p>
        </div>
    """, unsafe_allow_html=True)

    # Interactive simulation toggle
    sim_col1, sim_col2 = st.columns([2, 3])
    with sim_col1:
        simulate_bbd = st.toggle(
            "🚀 Simulate Big Billion Days (Promotional Spike)",
            value=False,
            help="Simulate the sales demand surge when Big Billion Days promotional marketing campaign is active."
        )

    # Load or generate forecast according to toggle
    if simulate_bbd:
        try:
            sys.path.insert(0, BASE_DIR)
            fc_mod = importlib.import_module("3_forecast_model")
            _, active_forecast, _, _ = fc_mod.train_and_forecast(simulate_bbd=True)
        except Exception:
            # Fallback inline adjustment
            active_forecast = df_forecast.copy()
            active_forecast['Is_BBD_Event'] = [1 if i < 15 else 0 for i in range(len(active_forecast))]
            active_forecast['Forecasted_Sales'] = active_forecast['Forecasted_Sales'] * 1.45
    else:
        active_forecast = df_forecast.copy()

    # Calculate metrics
    projected_revenue = active_forecast['Forecasted_Sales'].sum()
    peak_day_sales = active_forecast['Forecasted_Sales'].max()
    peak_date = active_forecast.loc[active_forecast['Forecasted_Sales'].idxmax(), 'Order Date']

    m1, m2, m3 = st.columns(3)
    with m1:
        st.metric("Projected 30-Day Demand", f"₹{projected_revenue:,.2f}", delta="BBD Spike Enabled" if simulate_bbd else "Baseline Regular")
    with m2:
        st.metric("Peak Day Predicted Sales", f"₹{peak_day_sales:,.2f}", f"Peak on {peak_date}")
    with m3:
        avg_daily = active_forecast['Forecasted_Sales'].mean()
        st.metric("Daily Average Demand", f"₹{avg_daily:,.2f}")

    # Plotly Forecast Chart
    fig_fc = go.Figure()

    # Normal Line
    fig_fc.add_trace(go.Scatter(
        x=active_forecast['Order Date'],
        y=active_forecast['Forecasted_Sales'],
        mode='lines+markers',
        name='Forecasted Daily Sales',
        line=dict(color='#2874F0', width=3),
        marker=dict(size=6, color='#2874F0'),
        fill='tozeroy',
        fillcolor='rgba(40, 116, 240, 0.12)',
        hovertemplate='<b>Date: %{x}</b><br>Forecast: ₹%{y:,.2f}<extra></extra>'
    ))

    # Highlight BBD Event Days if any
    bbd_days = active_forecast[active_forecast['Is_BBD_Event'] == 1]
    if not bbd_days.empty:
        fig_fc.add_trace(go.Scatter(
            x=bbd_days['Order Date'],
            y=bbd_days['Forecasted_Sales'],
            mode='markers',
            name='BBD Promo Days',
            marker=dict(size=10, color='#FF9F00', symbol='diamond', line=dict(color='#ffffff', width=1.5)),
            hovertemplate='<b>⚡ BBD Event Day: %{x}</b><br>Surge Forecast: ₹%{y:,.2f}<extra></extra>'
        ))

    fig_fc.update_layout(
        template='plotly_dark',
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
        xaxis=dict(showgrid=True, gridcolor='#2a313d', title='Order Date (Daily Granularity)'),
        yaxis=dict(showgrid=True, gridcolor='#2a313d', title='Forecasted Sales (₹)'),
        legend=dict(orientation='h', yanchor='bottom', y=1.02, xanchor='right', x=1),
        margin=dict(l=10, r=10, t=10, b=10),
        height=380
    )
    st.plotly_chart(fig_fc, use_container_width=True)

    # Detailed Table View
    with st.expander("📋 View Detailed 30-Day Forecast Data Table", expanded=False):
        table_df = active_forecast[['Order Date', 'DayOfWeek', 'Is_BBD_Event', 'Forecasted_Sales']].copy()
        day_names = {0: 'Monday', 1: 'Tuesday', 2: 'Wednesday', 3: 'Thursday', 4: 'Friday', 5: 'Saturday', 6: 'Sunday'}
        table_df['Day_Name'] = table_df['DayOfWeek'].map(day_names)
        table_df['BBD_Active'] = table_df['Is_BBD_Event'].apply(lambda x: "⚡ Active" if x == 1 else "Normal")
        table_df['Forecasted_Sales_INR'] = table_df['Forecasted_Sales'].apply(lambda x: f"₹{x:,.2f}")

        display_table = table_df[['Order Date', 'Day_Name', 'BBD_Active', 'Forecasted_Sales_INR']]
        st.dataframe(display_table, use_container_width=True, height=280)
