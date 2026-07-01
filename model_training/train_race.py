import os
import pickle
import logging
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.preprocessing import LabelEncoder

# Configure logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

def train_race_model():
    logger.info("--- Training Race Standings Predictor (Model 2) ---")
    
    if not os.path.exists("data/race_features.csv"):
        raise FileNotFoundError("Race features CSV not found. Please run feature engineering first.")
        
    df = pd.read_csv("data/race_features.csv")
    
    # Preprocessing
    # Drop rows without target
    df = df.dropna(subset=["target_race_pos"])
    
    # Encoders
    driver_le = LabelEncoder()
    df["driver_encoded"] = driver_le.fit_transform(df["driver_id"])
    
    circuit_le = LabelEncoder()
    df["circuit_encoded"] = circuit_le.fit_transform(df["circuit_id"])
    
    # Define features
    feature_cols = [
        "round", "track_length_km", "slow_corners", "medium_corners", "fast_corners",
        "straights_count", "longest_straight_m", "downforce_level", "tyre_stress_level",
        "traction_demand", "braking_demand", "r_air_temp", "r_track_temp", "r_rainfall",
        "fp_best_lap", "fp_mean_lap", "fp_total_laps", "fp_best_pos", "fp_mean_pos",
        "fp_teammate_delta", "fp_car_ice_power", "fp_car_elec_power", "fp_car_downforce",
        "fp_car_straight_speed", "fp_car_slow_corner_speed", "fp_car_medium_corner_speed",
        "fp_car_fast_corner_speed",
        # Qualifying results
        "q_qualy_pos", "q_best_lap_ms", "q_car_straight_speed", "q_car_slow_corner_speed",
        "q_car_medium_corner_speed", "q_car_fast_corner_speed", "q_car_ice_power",
        "q_car_elec_power", "q_car_downforce",
        # Race context
        "grid_penalty", "starting_grid",
        # Historical context
        "driver_track_affinity", "driver_wet_experience",
        "driver_encoded", "circuit_encoded"
    ]
    
    # Filter features that actually exist in the df
    feature_cols = [c for c in feature_cols if c in df.columns]
    
    # Sort by race_weekend_id for proper query grouping in XGBRanker
    df = df.sort_values("race_weekend_id").reset_index(drop=True)
    
    # NDCG Rank target: higher is better
    # e.g., position 1 maps to score 22, position 22 maps to score 1
    df["target_score"] = 23 - df["target_race_pos"]
    
    X = df[feature_cols].copy()
    y = df["target_score"].copy()
    qid = df["race_weekend_id"].copy()
    
    # Train-test split (chronological: validation set is the last weekend)
    unique_weekends = sorted(df["race_weekend_id"].unique())
    if len(unique_weekends) >= 3:
        test_weekend = unique_weekends[-1]
        train_idx = df["race_weekend_id"] != test_weekend
        test_idx = df["race_weekend_id"] == test_weekend
        
        X_train, y_train, qid_train = X[train_idx], y[train_idx], qid[train_idx]
        X_val, y_val, qid_val = X[test_idx], y[test_idx], qid[test_idx]
        val_weekend_id = test_weekend
    else:
        # Fallback (no split, train on all)
        X_train, y_train, qid_train = X, y, qid
        X_val, y_val, qid_val = X, y, qid
        val_weekend_id = None
        
    # Handle missing values by using median per column
    medians = X_train.median()
    X_train = X_train.fillna(medians)
    X_val = X_val.fillna(medians)
    
    # XGBRanker model
    model = xgb.XGBRanker(
        n_estimators=200,
        max_depth=6,
        learning_rate=0.05,
        objective="rank:ndcg",
        eval_metric="ndcg",
        random_state=42
    )
    
    logger.info(f"Fitting XGBRanker on {len(X_train)} samples across {len(np.unique(qid_train))} query groups...")
    # fit model using qid
    model.fit(X_train, y_train, qid=qid_train, eval_set=[(X_val, y_val)], eval_qid=[qid_val], verbose=False)
    
    # Evaluate Validation Set
    if val_weekend_id is not None:
        preds = model.predict(X_val)
        val_df = df[test_idx].copy()
        val_df["pred_score"] = preds
        # Rank within the session (higher score means better position, i.e., rank 1)
        val_df["pred_rank"] = val_df["pred_score"].rank(method="first", ascending=False).astype(int)
        
        logger.info("Validation Weekend Race Predictions vs Actual:")
        for idx, row in val_df.sort_values("target_race_pos").iterrows():
            logger.info(f"  Driver: {row['driver_id']:15} | Grid: {row['starting_grid']:2d} | Predicted Rank: {row['pred_rank']:2d} | Actual Rank: {row['target_race_pos']:2d}")
            
    # Train final model on all data
    final_model = xgb.XGBRanker(
        n_estimators=200,
        max_depth=6,
        learning_rate=0.05,
        objective="rank:ndcg",
        eval_metric="ndcg",
        random_state=42
    )
    X_full = X.fillna(medians)
    final_model.fit(X_full, y, qid=qid)
    
    # Save artifacts
    os.makedirs("models", exist_ok=True)
    artifacts = {
        "model": final_model,
        "feature_cols": feature_cols,
        "driver_le": driver_le,
        "circuit_le": circuit_le,
        "medians": medians
    }
    
    with open("models/race_model.pkl", "wb") as f:
        pickle.dump(artifacts, f)
        
    logger.info("Successfully trained and saved Race Model artifact to models/race_model.pkl")

if __name__ == "__main__":
    train_race_model()
