import os
import pickle
import logging
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import mean_absolute_error

# Configure logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

def train_qualy_model():
    logger.info("--- Training Qualifying Predictor (Model 1) ---")
    
    if not os.path.exists("data/qualy_features.csv"):
        raise FileNotFoundError("Qualifying features CSV not found. Please run feature engineering first.")
        
    df = pd.read_csv("data/qualy_features.csv")
    
    # Preprocessing
    # Drop rows without target
    df = df.dropna(subset=["target_qualy_pos"])
    
    # Encoders
    driver_le = LabelEncoder()
    df["driver_encoded"] = driver_le.fit_transform(df["driver_id"])
    
    circuit_le = LabelEncoder()
    df["circuit_encoded"] = circuit_le.fit_transform(df["circuit_id"])
    
    # Define features
    feature_cols = [
        "round", "track_length_km", "slow_corners", "medium_corners", "fast_corners",
        "straights_count", "longest_straight_m", "downforce_level", "tyre_stress_level",
        "traction_demand", "braking_demand", "q_air_temp", "q_track_temp", "q_rainfall",
        "track_evolution", "fp_best_lap", "fp_mean_lap", "fp_total_laps", "fp_best_pos",
        "fp_mean_pos", "fp_teammate_delta", "fp_car_ice_power", "fp_car_elec_power",
        "fp_car_downforce", "fp_car_straight_speed", "fp_car_slow_corner_speed",
        "fp_car_medium_corner_speed", "fp_car_fast_corner_speed",
        "driver_track_affinity", "driver_wet_experience",
        "driver_encoded", "circuit_encoded"
    ]
    
    # Filter features that actually exist in the df
    feature_cols = [c for c in feature_cols if c in df.columns]
    
    X = df[feature_cols].copy()
    y = df["target_qualy_pos"].copy()
    
    # Train-test split (Grouped or chronologically: train on all except the last weekend)
    unique_weekends = df["race_weekend_id"].unique()
    if len(unique_weekends) >= 3:
        # Sort and take last weekend as test set
        unique_weekends = sorted(unique_weekends)
        test_weekend = unique_weekends[-1]
        train_idx = df["race_weekend_id"] != test_weekend
        test_idx = df["race_weekend_id"] == test_weekend
        
        X_train, y_train = X[train_idx], y[train_idx]
        X_val, y_val = X[test_idx], y[test_idx]
        val_weekend_id = test_weekend
    else:
        # Fallback to standard split
        X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42)
        val_weekend_id = None
        
    # Handle missing values by using median per column
    medians = X_train.median()
    X_train = X_train.fillna(medians)
    X_val = X_val.fillna(medians)
    
    # XGBoost model
    model = xgb.XGBRegressor(
        n_estimators=150,
        max_depth=5,
        learning_rate=0.08,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42
    )
    
    logger.info(f"Fitting XGBRegressor on {len(X_train)} samples...")
    model.fit(X_train, y_train)
    
    # Evaluate
    preds = model.predict(X_val)
    mae = mean_absolute_error(y_val, preds)
    logger.info(f"Qualifying position prediction MAE: {mae:.2f}")
    
    # Check ranking behavior on the validation weekend
    if val_weekend_id is not None:
        val_df = df[test_idx].copy()
        val_df["pred_raw"] = preds
        # Rank within the session (ascending raw predictions)
        val_df["pred_rank"] = val_df["pred_raw"].rank(method="first", ascending=True).astype(int)
        
        logger.info("Validation Weekend Qualifying Predictions vs Actual:")
        for idx, row in val_df.sort_values("target_qualy_pos").iterrows():
            logger.info(f"  Driver: {row['driver_id']:15} | Predicted Qualy Rank: {row['pred_rank']:2d} | Actual Qualy Rank: {row['target_qualy_pos']:2d}")
            
    # Train final model on all data
    final_model = xgb.XGBRegressor(
        n_estimators=150,
        max_depth=5,
        learning_rate=0.08,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42
    )
    X_full = X.fillna(medians)
    final_model.fit(X_full, y)
    
    # Save artifacts
    os.makedirs("models", exist_ok=True)
    artifacts = {
        "model": final_model,
        "feature_cols": feature_cols,
        "driver_le": driver_le,
        "circuit_le": circuit_le,
        "medians": medians
    }
    
    with open("models/qualy_model.pkl", "wb") as f:
        pickle.dump(artifacts, f)
        
    logger.info("Successfully trained and saved Qualifying Model artifact to models/qualy_model.pkl")

if __name__ == "__main__":
    train_qualy_model()
