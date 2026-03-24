import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import TimeSeriesSplit
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from xgboost import XGBRegressor
import joblib
import warnings
import os
warnings.filterwarnings("ignore")

# Ensure output directories exist
os.makedirs("models", exist_ok=True)
os.makedirs("output", exist_ok=True)

print("🚀 Starting Crypto Volatility Pipeline...")

# =============================================================================
# STEP 1: LOAD DATA
# =============================================================================
print("\n📊 Step 1: Loading dataset...")
df = pd.read_csv("dataset/dataset.csv", parse_dates=["date"])
print(f"   Dataset shape: {df.shape}")
print(f"   Columns: {df.columns.tolist()}")
print(f"   Date range: {df['date'].min()} to {df['date'].max()}")
print(f"   Unique coins: {df['crypto_name'].nunique()}")

# =============================================================================
# STEP 2: CLEAN DATA
# =============================================================================
print("\n🧹 Step 2: Cleaning data...")
df_clean = df[
    (df['close'] > 0) & 
    (df['volume'] > 0) & 
    (df['marketCap'] > 0) &
    (df['close'].notna())
].copy()

df_clean = df_clean.sort_values(['crypto_name', 'date']).reset_index(drop=True)
print(f"   After cleaning: {df_clean.shape}")

# =============================================================================
# STEP 3: TOP COINS (Most traded)
# =============================================================================
print("\n🏆 Step 3: Selecting top 5 coins by volume...")
top_coins = df_clean.groupby('crypto_name')['volume'].sum().nlargest(5).index
print(f"   Top coins: {list(top_coins)}")

df_top = df_clean[df_clean['crypto_name'].isin(top_coins)].copy()

# =============================================================================
# STEP 4: FEATURE ENGINEERING
# =============================================================================
print("\n🔧 Step 4: Feature Engineering...")

def create_features(df_group):
    """Create volatility features for one coin"""
    group = df_group.copy()
    
    # Log returns
    group['log_ret'] = np.log(group['close'] / group['close'].shift(1))
    
    # TARGET: Rolling volatility (30-day)
    group['vol_rolling_30'] = group['log_ret'].rolling(30, min_periods=10).std()
    
    # Features
    group['vol_rolling_7'] = group['log_ret'].rolling(7).std()
    group['vol_rolling_14'] = group['log_ret'].rolling(14).std()
    group['high_low_pct'] = (group['high'] - group['low']) / group['close']
    group['volume_mcap_ratio'] = group['volume'] / group['marketCap']
    group['volume_ma_7'] = group['volume'].rolling(7).mean()
    group['volume_ma_30'] = group['volume'].rolling(30).mean()
    group['sma_7'] = group['close'].rolling(7).mean()
    group['sma_30'] = group['close'].rolling(30).mean()
    group['price_momentum'] = group['close'] / group['sma_7'] - 1
    
    return group

df_featured = df_top.groupby('crypto_name', group_keys=False).apply(create_features)

# =============================================================================
# STEP 5: PREPARE TRAINING DATA
# =============================================================================
print("\n📈 Step 5: Preparing training data...")
feature_cols = [
    'high_low_pct', 'volume_mcap_ratio', 'volume_ma_7', 'volume_ma_30',
    'sma_7', 'sma_30', 'price_momentum', 'vol_rolling_7', 'vol_rolling_14'
]
target_col = 'vol_rolling_30'

df_train = df_featured.dropna(subset=feature_cols + [target_col]).copy()

scaler = StandardScaler()
X = scaler.fit_transform(df_train[feature_cols])
y = df_train[target_col].values

print(f"   Training samples: {X.shape[0]}")

# Save scaler and features
joblib.dump(scaler, "models/feature_scaler.pkl")
joblib.dump(feature_cols, "models/feature_columns.pkl")

# =============================================================================
# STEP 6: TRAIN-TEST SPLIT
# =============================================================================
print("\n⚖️ Step 6: Time-based split...")
split_idx = int(0.8 * len(X))
X_train, X_test = X[:split_idx], X[split_idx:]
y_train, y_test = y[:split_idx], y[split_idx:]

# =============================================================================
# STEP 7: TRAIN MODELS
# =============================================================================
print("\n🤖 Step 7: Training models...")

# XGBoost (best for volatility)
xgb_model = XGBRegressor(n_estimators=100, random_state=42, n_jobs=-1)
xgb_model.fit(X_train, y_train)
xgb_pred = xgb_model.predict(X_test)

# Random Forest
rf_model = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
rf_model.fit(X_train, y_train)
rf_pred = rf_model.predict(X_test)

# =============================================================================
# STEP 8: EVALUATION
# =============================================================================
print("\n📊 Step 8: Model Evaluation")
print("=" * 60)

def print_metrics(name, y_true, y_pred):
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    mae = mean_absolute_error(y_true, y_pred)
    r2 = r2_score(y_true, y_pred)
    print(f"{name:12} | RMSE: {rmse:.4f} | MAE: {mae:.4f} | R²: {r2:.3f}")

print_metrics("XGBoost", y_test, xgb_pred)
print_metrics("RandomForest", y_test, rf_pred)

# =============================================================================
# STEP 9: SAVE MODELS
# =============================================================================
print("\n💾 Step 9: Saving models...")
joblib.dump(xgb_model, "models/volatility_predictor.pkl")
joblib.dump(rf_model, "models/randomforest_model.pkl")

print("✅ BEST MODEL SAVED: models/volatility_predictor.pkl")

# =============================================================================
# STEP 10: PREDICTION FUNCTION
# =============================================================================
def predict_volatility(new_data_df):
    """Predict volatility for new 30-day data"""
    features_df = create_features(new_data_df)
    X_new = scaler.transform(features_df[feature_cols].iloc[-1:])
    pred = xgb_model.predict(X_new)[0]
    
    risk_level = "HIGH" if pred > 0.05 else "MEDIUM" if pred > 0.03 else "LOW"
    return {'volatility': pred, 'risk_level': risk_level}

# Test prediction
try:
    btc_data = df_top[df_top['crypto_name'] == 'Bitcoin'].tail(30).copy()
    if len(btc_data) > 0:
        result = predict_volatility(btc_data)
        print(f"\n🔮 Sample Prediction (Bitcoin): {result}")
    else:
        print("\n🔮 Bitcoin data not available for prediction")
except Exception as e:
    print(f"\n⚠️ Prediction error: {e}")

print("\n🎉 PIPELINE COMPLETE!")
print("📁 Check: models/, output/")
