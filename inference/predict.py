import os
import pickle
import logging
import argparse
import numpy as np
import pandas as pd
from data_extraction.db_client import get_db_client
from feature_engineering.extract_features import parse_time_str_to_ms
from data_extraction.db_client import normalize_driver_id

# Configure logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

def predict_weekend(year: int, round_num: int, use_actual_grid: bool = True):
    logger.info(f"--- Running Prediction Pipeline for {year} Round {round_num} ---")
    
    # Load model artifacts
    if not os.path.exists("models/qualy_model.pkl") or not os.path.exists("models/race_model.pkl"):
        raise FileNotFoundError("Model artifacts not found. Please train models first.")
        
    with open("models/qualy_model.pkl", "rb") as f:
        qualy_artifacts = pickle.load(f)
    with open("models/race_model.pkl", "rb") as f:
        race_artifacts = pickle.load(f)
        
    client = get_db_client()
    
    # 1. Fetch weekend details
    w_id = year * 100 + round_num
    res_w = client.table("race_weekends").select("*").eq("race_weekend_id", w_id).execute()
    if not res_w.data:
        raise ValueError(f"Race weekend {w_id} not found in database. Please run ingestion first.")
    wk = res_w.data[0]
    c_id = wk["circuit_id"]
    
    # Fetch circuit details
    res_c = client.table("circuits").select("*").eq("circuit_id", c_id).execute()
    c_info = res_c.data[0] if res_c.data else {}
    # Convert categories
    mapping = {"Minimum": 1, "Low": 2, "Medium": 3, "High": 4, "Maximum": 5}
    for col in ["downforce_level", "tyre_stress_level", "traction_demand", "braking_demand"]:
        if col in c_info and isinstance(c_info[col], str):
            c_info[col] = mapping.get(c_info[col], 3)
            
    # 2. Fetch sessions
    res_s = client.table("sessions").select("*").eq("race_weekend_id", w_id).execute()
    sessions_df = pd.DataFrame(res_s.data)
    
    if len(sessions_df) == 0:
        raise ValueError(f"No sessions found in database for weekend {w_id}.")
        
    fp_sess_ids = sessions_df[sessions_df["session_type"].isin(["FP1", "FP2", "FP3", "Sprint Shootout"])]["session_id"].tolist()
    q_sess_row = sessions_df[sessions_df["session_type"] == "Qualifying"]
    r_sess_row = sessions_df[sessions_df["session_type"] == "Race"]
    
    q_sess_id = q_sess_row.iloc[0]["session_id"] if not q_sess_row.empty else None
    r_sess_id = r_sess_row.iloc[0]["session_id"] if not r_sess_row.empty else None
    
    # Track evolution
    track_evolution = 0.0
    res_fp = client.table("free_practice").select("*").in_("session_id", fp_sess_ids).execute()
    fp_df = pd.DataFrame(res_fp.data)
    if len(fp_df) > 0:
        fp_df["driver_id"] = fp_df["driver_id"].apply(normalize_driver_id)
    
    if len(fp_sess_ids) >= 2 and len(fp_df) > 0:
        fp_sess_ids_sorted = sorted(fp_sess_ids)
        first_fp_laps = fp_df[fp_df["session_id"] == fp_sess_ids_sorted[0]]["avg_lap_ms"].dropna()
        last_fp_laps = fp_df[fp_df["session_id"] == fp_sess_ids_sorted[-1]]["avg_lap_ms"].dropna()
        if len(first_fp_laps) > 0 and len(last_fp_laps) > 0:
            avg_fp_first = first_fp_laps.mean()
            avg_fp_last = last_fp_laps.mean()
            track_evolution = (avg_fp_first - avg_fp_last) / avg_fp_first
            
    # Weather
    q_air_temp = q_sess_row.iloc[0]["avg_air_temp"] if not q_sess_row.empty else 20.0
    q_track_temp = q_sess_row.iloc[0]["avg_track_temp"] if not q_sess_row.empty else 30.0
    q_rainfall = q_sess_row.iloc[0]["rainfall"] if not q_sess_row.empty else 0
    
    r_air_temp = r_sess_row.iloc[0]["avg_air_temp"] if not r_sess_row.empty else 20.0
    r_track_temp = r_sess_row.iloc[0]["avg_track_temp"] if not r_sess_row.empty else 30.0
    r_rainfall = r_sess_row.iloc[0]["rainfall"] if not r_sess_row.empty else 0
    
    # 3. Compile practice statistics per driver
    driver_practice_stats = {}
    if len(fp_df) > 0:
        for drv, d_grp in fp_df.groupby("driver_id"):
            best_lap = d_grp["fastest_lap_ms"].min()
            mean_lap = d_grp["avg_lap_ms"].mean()
            total_laps = d_grp["laps_run"].sum()
            best_pos = d_grp["position"].min()
            mean_pos = d_grp["position"].mean()
            
            # teammate delta
            deltas = d_grp["median_lap_ms"] - d_grp["teammate_median_lap_ms"]
            teammate_delta = deltas.mean() if not deltas.isna().all() else 0.0
            
            # telemetry
            car_ice = d_grp["car_ice_power"].mean()
            car_elec = d_grp["car_elec_power"].mean()
            car_df = d_grp["car_downforce"].mean()
            car_st = d_grp["car_straight_speed"].mean()
            car_slow = d_grp["car_slow_corner_speed"].mean()
            car_med = d_grp["car_medium_corner_speed"].mean()
            car_fast = d_grp["car_fast_corner_speed"].mean()
            
            driver_practice_stats[drv] = {
                "fp_best_lap": best_lap,
                "fp_mean_lap": mean_lap,
                "fp_total_laps": total_laps,
                "fp_best_pos": best_pos,
                "fp_mean_pos": mean_pos,
                "fp_teammate_delta": teammate_delta,
                "fp_car_ice_power": car_ice,
                "fp_car_elec_power": car_elec,
                "fp_car_downforce": car_df,
                "fp_car_straight_speed": car_st,
                "fp_car_slow_corner_speed": car_slow,
                "fp_car_medium_corner_speed": car_med,
                "fp_car_fast_corner_speed": car_fast
            }
            
    if not driver_practice_stats:
        raise ValueError(f"No practice session data found in database for weekend {w_id}. Run ingestion first.")
        
    drivers_list = list(driver_practice_stats.keys())
    
    # 4. Predict Qualifying (Model 1)
    qualy_input_rows = []
    
    # Historical driver stats
    res_past_races = client.table("race_results").select("session_id, driver_id, position").execute()
    past_race_df = pd.DataFrame(res_past_races.data)
    if len(past_race_df) > 0:
        past_race_df["driver_id"] = past_race_df["driver_id"].apply(normalize_driver_id)
    
    res_all_w = client.table("race_weekends").select("race_weekend_id, date, circuit_id").execute()
    all_w_df = pd.DataFrame(res_all_w.data)
    
    res_all_s = client.table("sessions").select("session_id, race_weekend_id, session_type, rainfall").execute()
    all_s_df = pd.DataFrame(res_all_s.data)
    
    current_date = pd.to_datetime(wk["date"])
    
    for drv in drivers_list:
        p_stats = driver_practice_stats[drv]
        
        # Calculate historical driver stats BEFORE this weekend
        historical_affinity = 11.0
        historical_wet_exp = 11.0
        
        if len(past_race_df) > 0 and len(all_w_df) > 0:
            all_w_df["date"] = pd.to_datetime(all_w_df["date"])
            past_weekend_ids = all_w_df[all_w_df["date"] < current_date]["race_weekend_id"].tolist()
            if past_weekend_ids:
                past_race_sessions = all_s_df[all_s_df["race_weekend_id"].isin(past_weekend_ids) & (all_s_df["session_type"] == "Race")]["session_id"].tolist()
                if past_race_sessions:
                    drv_past_races = past_race_df[(past_race_df["session_id"].isin(past_race_sessions)) & (past_race_df["driver_id"] == drv)]["position"].dropna()
                    
                    # Calculate affinity (at this track)
                    past_c_weekends = all_w_df[(all_w_df["date"] < current_date) & (all_w_df["circuit_id"] == c_id)]["race_weekend_id"].tolist()
                    if past_c_weekends:
                        past_c_race_sess = all_s_df[all_s_df["race_weekend_id"].isin(past_c_weekends) & (all_s_df["session_type"] == "Race")]["session_id"].tolist()
                        drv_c_races = past_race_df[(past_race_df["session_id"].isin(past_c_race_sess)) & (past_race_df["driver_id"] == drv)]["position"].dropna()
                        if len(drv_c_races) > 0:
                            historical_affinity = drv_c_races.mean()
                            
                    # Calculate wet experience
                    past_wet_sessions = all_s_df[all_s_df["race_weekend_id"].isin(past_weekend_ids) & (all_s_df["session_type"] == "Race") & (all_s_df["rainfall"] == 1)]["session_id"].tolist()
                    if past_wet_sessions:
                        drv_wet_races = past_race_df[(past_race_df["session_id"].isin(past_wet_sessions)) & (past_race_df["driver_id"] == drv)]["position"].dropna()
                        if len(drv_wet_races) > 0:
                            historical_wet_exp = drv_wet_races.mean()
                            
        # Label Encoding maps
        driver_enc = qualy_artifacts["driver_le"].transform([drv])[0] if drv in qualy_artifacts["driver_le"].classes_ else 0
        circuit_enc = qualy_artifacts["circuit_le"].transform([c_id])[0] if c_id in qualy_artifacts["circuit_le"].classes_ else 0
        
        row = {
            "driver_id": drv,
            "round": round_num,
            "track_length_km": c_info.get("track_length_km", 5.0),
            "slow_corners": c_info.get("slow_corners", 5),
            "medium_corners": c_info.get("medium_corners", 5),
            "fast_corners": c_info.get("fast_corners", 5),
            "straights_count": c_info.get("straights_count", 3),
            "longest_straight_m": c_info.get("longest_straight_m", 800),
            "downforce_level": c_info.get("downforce_level", 3),
            "tyre_stress_level": c_info.get("tyre_stress_level", 3),
            "traction_demand": c_info.get("traction_demand", 3),
            "braking_demand": c_info.get("braking_demand", 3),
            "q_air_temp": q_air_temp,
            "q_track_temp": q_track_temp,
            "q_rainfall": q_rainfall,
            "track_evolution": track_evolution,
            **p_stats,
            "driver_track_affinity": historical_affinity,
            "driver_wet_experience": historical_wet_exp,
            "driver_encoded": driver_enc,
            "circuit_encoded": circuit_enc
        }
        qualy_input_rows.append(row)
        
    qualy_input_df = pd.DataFrame(qualy_input_rows)
    X_q = qualy_input_df[qualy_artifacts["feature_cols"]].copy()
    X_q = X_q.fillna(qualy_artifacts["medians"])
    
    # Predict qualy positions
    qualy_preds = qualy_artifacts["model"].predict(X_q)
    qualy_input_df["raw_qualy_pred"] = qualy_preds
    # Rank them ascending
    qualy_input_df["pred_qualy_pos"] = qualy_input_df["raw_qualy_pred"].rank(method="first", ascending=True).astype(int)
    
    # 5. Fetch actual qualifying results if available
    actual_q_pos = {}
    actual_q_best_lap = {}
    actual_q_tel = {}
    if q_sess_id:
        res_q_results = client.table("qualifying_results").select("*").eq("session_id", q_sess_id).execute()
        for q_row in res_q_results.data:
            drv = normalize_driver_id(q_row["driver_id"])
            actual_q_pos[drv] = q_row["position"]
            actual_q_best_lap[drv] = min(
                [parse_time_str_to_ms(q_row.get(col)) for col in ["q1_time", "q2_time", "q3_time"] if parse_time_str_to_ms(q_row.get(col)) is not None],
                default=None
            )
            actual_q_tel[drv] = {
                "car_straight_speed": q_row.get("car_straight_speed", 230.0),
                "car_slow_corner_speed": q_row.get("car_slow_corner_speed", 90.0),
                "car_medium_corner_speed": q_row.get("car_medium_corner_speed", 145.0),
                "car_fast_corner_speed": q_row.get("car_fast_corner_speed", 240.0),
                "car_ice_power": q_row.get("car_ice_power", 9.7),
                "car_elec_power": q_row.get("car_elec_power", 9.7),
                "car_downforce": q_row.get("car_downforce", 7.5)
            }
            
    # 6. Predict Race Standings (Model 2)
    race_input_rows = []
    
    for idx, q_row in qualy_input_df.iterrows():
        drv = q_row["driver_id"]
        p_stats = driver_practice_stats[drv]
        
        # Decide starting grid & qualifying pace features
        if use_actual_grid and drv in actual_q_pos:
            grid = actual_q_pos[drv]
            q_pos = actual_q_pos[drv]
            q_best_lap = actual_q_best_lap.get(drv)
            q_tel = actual_q_tel.get(drv, {
                "car_straight_speed": p_stats["fp_car_straight_speed"],
                "car_slow_corner_speed": p_stats["fp_car_slow_corner_speed"],
                "car_medium_corner_speed": p_stats["fp_car_medium_corner_speed"],
                "car_fast_corner_speed": p_stats["fp_car_fast_corner_speed"],
                "car_ice_power": p_stats["fp_car_ice_power"],
                "car_elec_power": p_stats["fp_car_elec_power"],
                "car_downforce": p_stats["fp_car_downforce"]
            })
        else:
            grid = q_row["pred_qualy_pos"]
            q_pos = q_row["pred_qualy_pos"]
            q_best_lap = None  # fallback
            q_tel = {
                "car_straight_speed": p_stats["fp_car_straight_speed"],
                "car_slow_corner_speed": p_stats["fp_car_slow_corner_speed"],
                "car_medium_corner_speed": p_stats["fp_car_medium_corner_speed"],
                "car_fast_corner_speed": p_stats["fp_car_fast_corner_speed"],
                "car_ice_power": p_stats["fp_car_ice_power"],
                "car_elec_power": p_stats["fp_car_elec_power"],
                "car_downforce": p_stats["fp_car_downforce"]
            }
            
        grid_penalty = max(0, grid - q_pos)
        
        # Label Encoding maps
        driver_enc = race_artifacts["driver_le"].transform([drv])[0] if drv in race_artifacts["driver_le"].classes_ else 0
        circuit_enc = race_artifacts["circuit_le"].transform([c_id])[0] if c_id in race_artifacts["circuit_le"].classes_ else 0
        
        row = {
            "driver_id": drv,
            "round": round_num,
            "track_length_km": c_info.get("track_length_km", 5.0),
            "slow_corners": c_info.get("slow_corners", 5),
            "medium_corners": c_info.get("medium_corners", 5),
            "fast_corners": c_info.get("fast_corners", 5),
            "straights_count": c_info.get("straights_count", 3),
            "longest_straight_m": c_info.get("longest_straight_m", 800),
            "downforce_level": c_info.get("downforce_level", 3),
            "tyre_stress_level": c_info.get("tyre_stress_level", 3),
            "traction_demand": c_info.get("traction_demand", 3),
            "braking_demand": c_info.get("braking_demand", 3),
            "r_air_temp": r_air_temp,
            "r_track_temp": r_track_temp,
            "r_rainfall": r_rainfall,
            **p_stats,
            # Qualifying attributes
            "q_qualy_pos": q_pos,
            "q_best_lap_ms": q_best_lap,
            "q_car_straight_speed": q_tel["car_straight_speed"],
            "q_car_slow_corner_speed": q_tel["car_slow_corner_speed"],
            "q_car_medium_corner_speed": q_tel["car_medium_corner_speed"],
            "q_car_fast_corner_speed": q_tel["car_fast_corner_speed"],
            "q_car_ice_power": q_tel["car_ice_power"],
            "q_car_elec_power": q_tel["car_elec_power"],
            "q_car_downforce": q_tel["car_downforce"],
            "grid_penalty": grid_penalty,
            "starting_grid": grid,
            "driver_track_affinity": q_row["driver_track_affinity"],
            "driver_wet_experience": q_row["driver_wet_experience"],
            "driver_encoded": driver_enc,
            "circuit_encoded": circuit_enc
        }
        race_input_rows.append(row)
        
    race_input_df = pd.DataFrame(race_input_rows)
    X_r = race_input_df[race_artifacts["feature_cols"]].copy()
    X_r = X_r.fillna(race_artifacts["medians"])
    
    # Predict race scores
    race_preds = race_artifacts["model"].predict(X_r)
    race_input_df["pred_score"] = race_preds
    # Rank descending (highest score is rank 1)
    race_input_df["pred_race_pos"] = race_input_df["pred_score"].rank(method="first", ascending=False).astype(int)
    
    actual_race_pos = {}
    if r_sess_id:
        res_r_results = client.table("race_results").select("driver_id, position").eq("session_id", r_sess_id).execute()
        for r_row in res_r_results.data:
            actual_race_pos[normalize_driver_id(r_row["driver_id"])] = r_row["position"]
            
    # Output predictions
    print(f"\n==========================================")
    print(f" PREDICTIONS FOR {wk['name'].upper()} ({year})")
    print(f"==========================================")
    print(f"Using actual grid: {use_actual_grid}\n")
    print(f"{'DRIVER ID':20} | {'GRID (PRED)':11} | {'RACE (PRED)':11} | {'ACTUAL RACE':11}")
    print(f"-" * 65)
    
    predictions_log = []
    for idx, row in race_input_df.sort_values("pred_race_pos").iterrows():
        drv = row["driver_id"]
        pred_q = int(qualy_input_df[qualy_input_df["driver_id"] == drv]["pred_qualy_pos"].values[0])
        pred_r = int(row["pred_race_pos"])
        act_r = actual_race_pos.get(drv, "N/A")
        
        print(f"{drv:20} | {pred_q:11d} | {pred_r:11d} | {str(act_r):11}")
        predictions_log.append({
            "driver_id": drv,
            "predicted_qualy_pos": pred_q,
            "predicted_race_pos": pred_r,
            "actual_race_pos": act_r
        })
        
    print(f"==========================================\n")
    return predictions_log

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Predict race results using trained F1 models.")
    parser.add_argument("--year", type=int, default=2026, help="Season year (e.g. 2026)")
    parser.add_argument("--round", type=int, required=True, help="Round number (e.g. 7)")
    parser.add_argument("--use-predicted-grid", action="store_true", help="Use predicted qualifying grid instead of actual grid data for predictions")
    args = parser.parse_args()
    
    predict_weekend(args.year, args.round, not args.use_predicted_grid)
