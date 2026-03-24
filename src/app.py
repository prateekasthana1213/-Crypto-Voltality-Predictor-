import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import joblib
import sys
import os

# Add src directory to path for imports
sys.path.append(os.path.dirname(__file__))
from pipeline import predict_volatility, create_features  # Import from pipeline

st.set_page_config(page_title="Crypto Volatility Predictor", layout="wide")

st.title("Crypto Volatility Predictor")
st.markdown("**Upload your CSV → Select coin → Get volatility forecast**")

# Load model
@st.cache_resource
def load_model():
    return joblib.load("models/volatility_predictor.pkl")

model = load_model()

uploaded_file = st.file_uploader(" dataset.csv", type="csv")

if uploaded_file:
    df = pd.read_csv(uploaded_file, parse_dates=["date"])
    st.success(f" Loaded {df.shape[0]} rows")
    
    coins = sorted(df['crypto_name'].unique())
    coin = st.selectbox("🪙 Select Coin", coins)
    
    coin_data = df[df['crypto_name']==coin].tail(60).sort_values('date')
    
    col1, col2 = st.columns(2)
    with col1:
        st.metric("Current Price", f"${coin_data['close'].iloc[-1]:.2f}")
    with col2:
        if st.button("🔮 PREDICT VOLATILITY", type="primary"):
            result = predict_volatility(coin_data)
            st.metric("Predicted 30-Day Volatility", f"{result['volatility']:.4f}")
            st.metric("Risk Level", result['risk_level'])
            
            # Plot
            st.subheader("📈 Recent Price & Predicted Volatility")
            fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 8))
            ax1.plot(coin_data['date'], coin_data['close'])
            ax1.set_title(f"{coin} Price")
            
            coin_data['log_ret'] = np.log(coin_data['close']/coin_data['close'].shift(1))
            coin_data['vol'] = coin_data['log_ret'].rolling(30).std()
            ax2.plot(coin_data['date'], coin_data['vol'])
            ax2.axhline(result['volatility'], color='red', linestyle='--', label='Predicted')
            ax2.legend()
            ax2.set_title("Rolling Volatility")
            
            st.pyplot(fig)
