# 📊 PSX QuantAnalyst Pro

**AI-Powered Stock Trend Forecasting for the Pakistan Stock Exchange**

##  About The Project

PSX QuantAnalyst Pro is a financial intelligence dashboard designed to assist retail investors in the Pakistan Stock Exchange (PSX). Instead of relying on gut feelings, this tool uses **Machine Learning** and **Quantitative Finance** to analyze historical patterns and predict future price movements.

We focused on two major blue-chip companies: **Lucky Cement (LUCK)** and **Pakistan Petroleum (PPL)**.

The system processes 10 years of historical data, calculates complex technical indicators (like RSI, Momentum, and Volatility), and uses a **K-Nearest Neighbors (KNN)** classifier to generate "BUY" or "SELL" signals with a confidence score.

---

##  Live Demo
Check out the live application here: **[ Click to Open Dashboard](https://psx-quant-analyst-4hsv72vhyjn2vepvixwirp.streamlit.app/)**

*(If the app is sleeping, give it a minute to wake up!)*

---

##Key Features

* ** AI Prediction Engine:** Uses a trained KNN model to classify market trends (Buy/Sell) with an associated confidence percentage.
* ** Interactive Technical Charts:** Visualizes price history with candlestick charts using Plotly.
* ** Real-Time Metrics:** Computes live indicators including:
    * **RSI (14):** To detect Overbought/Oversold conditions.
    * **Momentum:** To gauge the speed of the trend.
    * **Volatility:** To measure market risk.
* ** Monte Carlo Simulation:** Simulates 50 distinct future price paths to visualize potential risk and uncertainty over the next 30 days.
* ** Fundamental Data:** Provides snapshot summaries of company market cap, P/E ratios, and latest news.

---

##  How It Works (The Science)

We didn't just throw raw data into a model. We built a robust pipeline:

### 1. Data Collection 
We source raw market data (Open, High, Low, Close, Volume) from **Yahoo Finance** via the `yfinance` API. The dataset spans from **2015 to Present** (~5,000+ trading days).

### 2. Feature Engineering 
Raw prices confuse AI models. We transformed the data into "behavioral" features:
* **Lag Features:** We shifted returns by 1, 2, 3, 5, and 7 days so the model has "memory" of past sequences.
* **Technical Indicators:** We coded financial formulas from scratch for RSI, Moving Averages (SMA 10/20/50), and Volatility.
* **Scaling:** All data is normalized (MinMax/Standard Scaling) to ensure features like "Volume" (millions) don't overpower "Returns" (decimals).

### 3. The Model (KNN) 
After testing Random Forest, SVM, and Logistic Regression, we found **K-Nearest Neighbors (KNN)** performed best.
* *Why?* Stock markets are driven by repeating psychological patterns. KNN works by finding historical days that look mathematically similar to *today* and predicting based on what happened next in those specific instances.

---

##  Tech Stack

* **Frontend:** [Streamlit](https://streamlit.io/) (Python Web Framework)
* **Data Manipulation:** Pandas, NumPy
* **Machine Learning:** Scikit-Learn, Joblib
* **Visualization:** Plotly Graph Objects
* **Data Source:** yfinance (Yahoo Finance API)

---

## 👥 Team Members

- **Tahir Mehmood** — [LinkedIn](https://www.linkedin.com/in/tahir-mehmood-622a412a0/)
- **Mohid Arshad** — [GitHub](https://github.com/akamohid) | [LinkedIn](https://www.linkedin.com/in/akamohid/)  
- **Mohammad Hasnain** — [LinkedIn](https://www.linkedin.com/in/mohammad-hasnain-3670452a7/)  
