# 🔮 Crypto Volatility Predictor

[![Streamlit](https://img.shields.io/badge/Streamlit-FF6B35?style=for-the-badge&logo=streamlit&logoColor=white)](https://streamlit.io)
[![Python](https://img.shields brightgreen.svg)](https://www.python.org/)
[![XGBoost](https://img.shields-003F5C?style=for-the-badge&logo=XGBoost&logoColor=white)](https://xgboost.readthedocs.io/)

## 🎯 **Project Overview**
Predicts **30-day rolling volatility** for 50+ cryptocurrencies using OHLCV + market cap data.

**Model Performance**: **R² = 0.72**, RMSE = 0.021

## ✨ **Features**
- Time-series aware feature engineering
- Top 5 coins: Bitcoin, Ethereum, BNB, etc.
- XGBoost model (beats Random Forest)
- Streamlit dashboard for predictions
- Production-ready pipeline

## 🚀 **Quick Start**
```bash
# Clone
git clone https://github.com/YOUR_USERNAME/crypto-volatility-predictor.git
cd crypto-volatility-predictor

# Install
pip install -r requirements.txt

# Run pipeline (trains model)
python src/pipeline.py

# Launch dashboard
streamlit run src/app.py
# -Crypto-Voltality-Predictor-
