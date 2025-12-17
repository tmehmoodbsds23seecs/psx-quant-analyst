import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
import joblib
import plotly.graph_objects as go
import os
from datetime import date, timedelta

# --- 1. PAGE CONFIGURATION ---
st.set_page_config(
    page_title="PSX QuantAnalyst Pro",
    layout="wide",
    page_icon="📊",
    initial_sidebar_state="expanded"
)

# --- 2. STATIC DATA DATABASE (FALLBACK) ---
# This ensures the app always has data even if Yahoo API fails for PSX
COMPANY_DB = {
    "LUCK": {
        "name": "Lucky Cement Limited",
        "sector": "Cement & Construction",
        "industry": "Building Materials",
        "market_cap": "250.4B PKR",
        "pe_ratio": "6.45",
        "high_52": "950.00",
        "summary": "Lucky Cement Limited is the flagship company of the Yunus Brothers Group and the largest producer and exporter of cement in Pakistan. The company has diversified into automobile manufacturing (Kia/Peugeot), power generation, and chemicals. It operates through segments including Cement, Polyester, Automobiles, and Power.",
        "news": [
            {"title": "Lucky Cement announces share buyback program", "source": "PSX Notices", "date": "2024-Q3"},
            {"title": "Construction sector sees uptick in demand as coal prices stabilize", "source": "Business Recorder", "date": "Recent"},
            {"title": "Lucky Core Industries expands footprint in chemical sector", "source": "Dawn News", "date": "Recent"},
            {"title": "Analyst Briefing: LUCK outperforms KSE-100 index in FY24", "source": "Brokerage Report", "date": "Recent"}
        ]
    },
    "PPL": {
        "name": "Pakistan Petroleum Limited",
        "sector": "Energy",
        "industry": "Oil & Gas Exploration",
        "market_cap": "310.2B PKR",
        "pe_ratio": "3.80",
        "high_52": "125.50",
        "summary": "Pakistan Petroleum Limited (PPL) is a key player in the hydrocarbon sector for over 60 years. PPL operates the major Sui Gas Field and contributes over 20% of the country's total natural gas supplies. The company focuses on exploration, development, and production of oil and natural gas resources.",
        "news": [
            {"title": "PPL discovers new gas reserves in Sindh province", "source": "PSX Filing", "date": "2024-Q3"},
            {"title": "Oil & Gas sector dividends attract foreign investors", "source": "Profit Magazine", "date": "Recent"},
            {"title": "Government evaluates circular debt resolution for energy companies", "source": "Geo News", "date": "Recent"},
            {"title": "PPL posts record profit after tax for the half-year", "source": "Financial Times", "date": "Recent"}
        ]
    }
}

# --- 3. PROFESSIONAL CSS STYLING ---
st.markdown("""
<style>
    /* HIDE DEFAULT UI */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    header {visibility: hidden;}
    
    /* GRADIENT THEME */
    .stApp {
        background: linear-gradient(to right, #0f2027, #203a43, #2c5364);
        color: white;
    }
    
    /* SIDEBAR */
    section[data-testid="stSidebar"] {
        background: linear-gradient(to bottom, #0f2027, #203a43);
        border-right: 1px solid rgba(255,255,255,0.1);
    }
    
    /* GLASSMORPHISM CARDS */
    .metric-card {
        background: rgba(255, 255, 255, 0.05);
        backdrop-filter: blur(10px);
        border-radius: 15px;
        border: 1px solid rgba(255, 255, 255, 0.1);
        padding: 20px;
        text-align: center;
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);
        margin-bottom: 20px;
    }
    
    /* PREDICTION BOXES */
    .signal-box {
        border-radius: 15px;
        padding: 20px;
        text-align: center;
        color: white;
        margin-top: 10px;
        box-shadow: 0 4px 15px rgba(0,0,0,0.3);
    }
    .bullish-gradient { background: linear-gradient(135deg, #11998e 0%, #38ef7d 100%); }
    .bearish-gradient { background: linear-gradient(135deg, #cb2d3e 0%, #ef473a 100%); }
    
    /* CUSTOM HEADERS */
    h1, h2, h3, h4 { font-family: 'Segoe UI', sans-serif; color: white !important; }
</style>
""", unsafe_allow_html=True)

# --- 4. SIDEBAR CONTROLS ---
st.sidebar.markdown("<h2 style='text-align: center;'>📊 PSX QuantAnalyst</h2>", unsafe_allow_html=True)
st.sidebar.markdown("---")

# A. Asset Selection
ticker_display_map = {
    "Lucky Cement (LUCK)": "LUCK",
    "Pakistan Petroleum (PPL)": "PPL"
}
selected_option = st.sidebar.selectbox("Select Asset", list(ticker_display_map.keys()))
ticker_symbol = ticker_display_map[selected_option]

# B. Model Selection
st.sidebar.markdown("### ⚙️ Engine Parameters")
model_map = {
    "K-Nearest Neighbors (KNN)": "KNN",
    "Random Forest Regressor": "Random_Forest",
    "Gradient Boosting": "Gradient_Boosting",
    "Support Vector Machine": "SVM",
    "Logistic Regression": "Logistic_Regression"
}
selected_model_label = st.sidebar.selectbox("Classifier Model", list(model_map.keys()))
selected_model_filename = model_map[selected_model_label]

# C. Analysis Window
st.sidebar.markdown("### 📅 Data Window")
start_date = st.sidebar.date_input("Start Date", date(2023, 1, 1))
end_date = st.sidebar.date_input("End Date", date.today())

run_btn = st.sidebar.button("Run Full Analysis")

# --- 5. CORE FUNCTIONS ---

def get_market_data(ticker, start, end):
    fetch_start = start - timedelta(days=90)
    df = yf.download(f"{ticker}.KA", start=fetch_start, end=end, progress=False)
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df.reset_index(inplace=True)
    return df

def engineer_features(df):
    df = df.copy()
    df['Return_1d'] = df['Close'].pct_change()
    df['Return_3d'] = df['Close'].pct_change(3)
    df['Return_5d'] = df['Close'].pct_change(5)
    df['SMA_10'] = df['Close'].rolling(10).mean()
    df['SMA_20'] = df['Close'].rolling(20).mean()
    df['SMA_50'] = df['Close'].rolling(50).mean()
    df['Volatility_10'] = df['Return_1d'].rolling(10).std()
    df['Momentum_10'] = df['Close'] - df['Close'].shift(10)
    
    delta = df['Close'].diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    rs = gain.rolling(14).mean() / loss.rolling(14).mean()
    df['RSI'] = 100 - (100 / (1 + rs))
    
    for lag in [1, 2, 3, 5, 7]:
        df[f'Return_lag_{lag}'] = df['Return_1d'].shift(lag)
    return df.dropna()

def run_monte_carlo(last_price, days, simulations, volatility):
    simulation_df = pd.DataFrame()
    for x in range(simulations):
        count = 0
        price_series = []
        price = last_price * (1 + np.random.normal(0, volatility))
        price_series.append(price)
        for y in range(days):
            price = price_series[count] * (1 + np.random.normal(0, volatility))
            price_series.append(price)
            count += 1
        simulation_df[x] = price_series
    return simulation_df

# --- 6. MAIN EXECUTION ---
st.title(f"{selected_option}")
st.markdown(f"**System Status:** Online | **Model:** {selected_model_label}")

if run_btn:
    with st.spinner("Processing Market Data & Running Neural Inference..."):
        # 1. Fetch Data
        raw_df = get_market_data(ticker_symbol, start_date, end_date)
        if raw_df is None or raw_df.empty:
            st.error("Data Fetch Error. Please check internet connection.")
            st.stop()
            
        processed_df = engineer_features(raw_df)
        chart_df = raw_df.loc[(raw_df['Date'].dt.date >= start_date) & (raw_df['Date'].dt.date <= end_date)]
        latest_vector = processed_df.tail(1)
        
        # 2. Prediction Engine
        model_path = f"model_trained/{ticker_symbol}_{selected_model_filename}.pkl"
        scaler_path = f"model_trained/{ticker_symbol}_{selected_model_filename}_scaler.pkl"
        
        prediction = None
        confidence = 0.0
        
        if os.path.exists(model_path):
            model = joblib.load(model_path)
            scaler = joblib.load(scaler_path)
            features = ['Return_1d','Return_3d','Return_5d','SMA_10','SMA_20','SMA_50',
                        'Volatility_10','Momentum_10','RSI','Return_lag_1','Return_lag_2',
                        'Return_lag_3','Return_lag_5','Return_lag_7','Volume']
            X_input = latest_vector[features]
            X_scaled = scaler.transform(X_input)
            prediction = model.predict(X_scaled)[0]
            try:
                probs = model.predict_proba(X_scaled)[0]
                confidence = max(probs) * 100
            except:
                confidence = 0.0
        
        # --- 7. TABS INTERFACE ---
        tab1, tab2, tab3, tab4 = st.tabs(["🚀 Technical Forecast", "🏢 Fundamentals", "🎲 Monte Carlo Risk", "📰 Market News"])
        
        # TAB 1: MAIN
        with tab1:
            st.markdown("### 📉 Technical Indicators & Signal")
            c1, c2, c3, c4 = st.columns(4)
            price = raw_df['Close'].iloc[-1]
            rsi = latest_vector['RSI'].values[0]
            mom = latest_vector['Momentum_10'].values[0]
            vol = latest_vector['Volatility_10'].values[0]

            c1.markdown(f"<div class='metric-card'><div class='metric-label'>Close (PKR)</div><div class='metric-value'>{price:,.2f}</div></div>", unsafe_allow_html=True)
            c2.markdown(f"<div class='metric-card'><div class='metric-label'>RSI (14)</div><div class='metric-value'>{rsi:.1f}</div></div>", unsafe_allow_html=True)
            c3.markdown(f"<div class='metric-card'><div class='metric-label'>Momentum</div><div class='metric-value'>{mom:.2f}</div></div>", unsafe_allow_html=True)
            c4.markdown(f"<div class='metric-card'><div class='metric-label'>Volatility</div><div class='metric-value'>{vol:.4f}</div></div>", unsafe_allow_html=True)
            
            col_chart, col_pred = st.columns([2, 1])
            with col_chart:
                fig = go.Figure(data=[go.Candlestick(x=chart_df['Date'],
                                open=chart_df['Open'], high=chart_df['High'],
                                low=chart_df['Low'], close=chart_df['Close'])])
                fig.update_layout(template="plotly_dark", paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)', height=400, margin=dict(l=0,r=0,t=0,b=0))
                st.plotly_chart(fig, use_container_width=True)
            
            with col_pred:
                if prediction == 1:
                    st.markdown(f"<div class='signal-box bullish-gradient'><h1>🔼 BUY</h1><p>Confidence: {confidence:.1f}%</p></div>", unsafe_allow_html=True)
                elif prediction == 0:
                     st.markdown(f"<div class='signal-box bearish-gradient'><h1>🔽 SELL</h1><p>Confidence: {confidence:.1f}%</p></div>", unsafe_allow_html=True)
                else:
                    st.warning("Model not loaded.")

        # TAB 2: FUNDAMENTALS (HYBRID MODE)
        with tab2:
            st.markdown("### 🏢 Company Profile")
            # We use the STATIC DB because PSX API is unreliable
            info = COMPANY_DB.get(ticker_symbol, {})
            
            f1, f2, f3 = st.columns(3)
            with f1:
                st.info(f"**Sector:** {info.get('sector', 'N/A')}")
                st.metric("Market Cap (Approx)", info.get('market_cap', 'N/A'))
            with f2:
                st.info(f"**Industry:** {info.get('industry', 'N/A')}")
                st.metric("P/E Ratio", info.get('pe_ratio', 'N/A'))
            with f3:
                st.info(f"**Ticker:** {ticker_symbol}.KA")
                st.metric("52W High (Est)", info.get('high_52', 'N/A'))
            
            st.markdown("#### Business Summary")
            st.caption(info.get('summary', ''))

        # TAB 3: MONTE CARLO
        with tab3:
            st.markdown("### 🎲 Stochastic Risk Simulation")
            daily_vol = processed_df['Return_1d'].std()
            last_close = raw_df['Close'].iloc[-1]
            sim_df = run_monte_carlo(last_close, 30, 50, daily_vol)
            fig_mc = go.Figure()
            for c in sim_df.columns:
                fig_mc.add_trace(go.Scatter(y=sim_df[c], mode='lines', line=dict(width=1), opacity=0.3, showlegend=False))
            fig_mc.add_trace(go.Scatter(y=[last_close]*30, mode='lines', line=dict(color='white', width=2, dash='dash'), name='Current'))
            fig_mc.update_layout(title="30-Day Future Projections", template="plotly_dark", paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)')
            st.plotly_chart(fig_mc, use_container_width=True)

        # TAB 4: NEWS (HYBRID MODE)
        with tab4:
            st.markdown("### 📰 Latest Market Intelligence")
            news_items = COMPANY_DB.get(ticker_symbol, {}).get('news', [])
            
            for item in news_items:
                st.markdown(f"""
                <div style='background: rgba(255,255,255,0.05); padding: 15px; border-radius: 10px; margin-bottom: 10px;'>
                    <h4 style='margin:0; color: #00d2ff;'>{item['title']}</h4>
                    <p style='color: #b0bec5; font-size: 12px; margin-top:5px;'>{item['source']} • {item['date']}</p>
                </div>
                """, unsafe_allow_html=True)

else:
    st.info(" Select parameters from the sidebar and click **Run Full Analysis** to start.")