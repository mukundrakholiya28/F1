import os
import logging
import argparse
import numpy as np
import pandas as pd
from data_extraction.db_client import get_db_client

# Configure logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

def parse_time_str_to_ms(time_str):
    """Parses timedelta string (e.g., '0 days 00:01:19.507000') into float milliseconds."""
    if not time_str or pd.isna(time_str) or str(time_str).strip() in ["None", "NaT", ""]:
        return None
    try:
        time_str = str(time_str).strip()
        if 'days' in time_str:
            parts = time_str.split('days')
            time_part = parts[1].strip()
        else:
            time_part = time_str
            
        time_parts = time_part.split(':')
        if len(time_parts) == 3:
            hours = float(time_parts[0])
            minutes = float(time_parts[1])
            seconds = float(time_parts[2])
        elif len(time_parts) == 2:
            hours = 0.0
            minutes = float(time_parts[0])
            seconds = float(time_parts[1])
        else:
            hours = 0.0
            minutes = 0.0
            seconds = float(time_parts[0])
            
        return (hours * 3600 + minutes * 60 + seconds) * 1000
    except Exception as e:
        logger.debug(f"Failed to parse time string {time_str}: {e}")
        return None

def build_features_dataset(start_year: int = 2021, end_year: int = 2026):
    """Queries Supabase tables and processes them into a unified feature set."""
    client = get_db_client()
    
    # 1. Fetch tables
    logger.info("Fetching raw tables from Supabase...")
    seasons_df = pd.DataFrame(client.table("seasons").select("*").execute().data)
    circuits_df = pd.DataFrame(client.table("circuits").select("*").execute().data)
    weekends_df = pd.DataFrame(client.table("race_weekends").select("*").execute().data)
    sessions_df = pd.DataFrame(client.table("sessions").select("*").execute().data)
    drivers_df = pd.DataFrame(client.table("drivers").select("*").execute().data)
    fp_df = pd.DataFrame(client.table("free_practice").select("*").execute().data)
    qualy_df = pd.DataFrame(client.table("qualifying_results").select("*").execute().data)
    race_df = pd.DataFrame(client.table("race_results").select("*").execute().data)
    
    from data_extraction.db_client import normalize_driver_id
    if len(fp_df) > 0:
        fp_df["driver_id"] = fp_df["driver_id"].apply(normalize_driver_id)
    if len(qualy_df) > 0:
        qualy_df["driver_id"] = qualy_df["driver_id"].apply(normalize_driver_id)
    if len(race_df) > 0:
        race_df["driver_id"] = race_df["driver_id"].apply(normalize_driver_id)
    
    logger.info(f"Loaded records: weekends={len(weekends_df)}, sessions={len(sessions_df)}, fp={len(fp_df)}, qualy={len(qualy_df)}, race={len(race_df)}")
    
    if len(weekends_df) == 0 or len(sessions_df) == 0:
        raise ValueError("Database tables are empty or could not be loaded.")
        
    # Filter weekends by years
    weekends_df = weekends_df[(weekends_df["year"] >= start_year) & (weekends_df["year"] <= end_year)]
    if len(weekends_df) == 0:
        logger.warning(f"No race weekends found in season range {start_year}-{end_year}.")
        return None, None
        
    # Sort weekends by date to handle historical features chronologically
    weekends_df["date"] = pd.to_datetime(weekends_df["date"])
    weekends_df = weekends_df.sort_values("date").reset_index(drop=True)
    
    # Pre-process circuit categoricals to numerical codes
    circuits_df = circuits_df.set_index("circuit_id")
    for col in ["downforce_level", "tyre_stress_level", "traction_demand", "braking_demand"]:
        if col in circuits_df.columns:
            # Map categories to simple numbers
            mapping = {"Minimum": 1, "Low": 2, "Medium": 3, "High": 4, "Maximum": 5}
            circuits_df[col] = circuits_df[col].map(mapping).fillna(3)  # default to medium
            
    # Process qualy times
    if len(qualy_df) > 0:
        qualy_df["q1_ms"] = qualy_df["q1_time"].apply(parse_time_str_to_ms)
        qualy_df["q2_ms"] = qualy_df["q2_time"].apply(parse_time_str_to_ms)
        qualy_df["q3_ms"] = qualy_df["q3_time"].apply(parse_time_str_to_ms)
        
        # Calculate best qualy lap time
        qualy_df["best_q_lap_ms"] = qualy_df[["q1_ms", "q2_ms", "q3_ms"]].min(axis=1)
        
    # Process practice lap times
    if len(fp_df) > 0:
        fp_df["fastest_lap_ms"] = pd.to_numeric(fp_df["fastest_lap_ms"], errors="coerce")
        fp_df["avg_lap_ms"] = pd.to_numeric(fp_df["avg_lap_ms"], errors="coerce")
        fp_df["median_lap_ms"] = pd.to_numeric(fp_df["median_lap_ms"], errors="coerce")
        fp_df["teammate_median_lap_ms"] = pd.to_numeric(fp_df["teammate_median_lap_ms"], errors="coerce")
        
    # We will build two datasets: one for qualifying, one for race
    qualy_rows = []
    race_rows = []
    
    # Pre-map sessions by race_weekend_id and type for fast lookup
    sessions_by_weekend = sessions_df.groupby("race_weekend_id")
    
    # Process each weekend
    for idx, wk in weekends_df.iterrows():
        w_id = wk["race_weekend_id"]
        w_year = wk["year"]
        w_round = wk["round"]
        c_id = wk["circuit_id"]
        w_date = wk["date"]
        
        # Get circuit details
        c_info = circuits_df.loc[c_id] if c_id in circuits_df.index else pd.Series(dtype=float)
        
        # Get session mappings for this weekend
        if w_id not in sessions_by_weekend.groups:
            continue
        w_sessions = sessions_by_weekend.get_group(w_id)
        
        fp_sess_ids = w_sessions[w_sessions["session_type"].isin(["FP1", "FP2", "FP3", "Sprint Shootout"])]["session_id"].tolist()
        q_sess_row = w_sessions[w_sessions["session_type"] == "Qualifying"]
        r_sess_row = w_sessions[w_sessions["session_type"] == "Race"]
        
        # 1. Track Evolution (percentage change of avg lap across all drivers from first to last practice)
        track_evolution = 0.0
        if len(fp_sess_ids) >= 2 and len(fp_df) > 0:
            # Find the first and last practice session IDs chronologically
            fp_sess_ids_sorted = sorted(fp_sess_ids)
            first_fp_laps = fp_df[fp_df["session_id"] == fp_sess_ids_sorted[0]]["avg_lap_ms"].dropna()
            last_fp_laps = fp_df[fp_df["session_id"] == fp_sess_ids_sorted[-1]]["avg_lap_ms"].dropna()
            if len(first_fp_laps) > 0 and len(last_fp_laps) > 0:
                avg_fp_first = first_fp_laps.mean()
                avg_fp_last = last_fp_laps.mean()
                track_evolution = (avg_fp_first - avg_fp_last) / avg_fp_first
                
        # 2. Query qualifying session and race session details
        q_sess_id = q_sess_row.iloc[0]["session_id"] if not q_sess_row.empty else None
        r_sess_id = r_sess_row.iloc[0]["session_id"] if not r_sess_row.empty else None
        
        # Qualifying weather
        q_air_temp = q_sess_row.iloc[0]["avg_air_temp"] if not q_sess_row.empty else 20.0
        q_track_temp = q_sess_row.iloc[0]["avg_track_temp"] if not q_sess_row.empty else 30.0
        q_rainfall = q_sess_row.iloc[0]["rainfall"] if not q_sess_row.empty else 0
        
        # Race weather
        r_air_temp = r_sess_row.iloc[0]["avg_air_temp"] if not r_sess_row.empty else 20.0
        r_track_temp = r_sess_row.iloc[0]["avg_track_temp"] if not r_sess_row.empty else 30.0
        r_rainfall = r_sess_row.iloc[0]["rainfall"] if not r_sess_row.empty else 0
        
        # 3. Practice aggregates per driver
        driver_practice_stats = {}
        if len(fp_sess_ids) > 0 and len(fp_df) > 0:
            fp_w_df = fp_df[fp_df["session_id"].isin(fp_sess_ids)]
            for drv, d_grp in fp_w_df.groupby("driver_id"):
                # Clean lap times
                best_lap = d_grp["fastest_lap_ms"].min()
                mean_lap = d_grp["avg_lap_ms"].mean()
                total_laps = d_grp["laps_run"].sum()
                best_pos = d_grp["position"].min()
                mean_pos = d_grp["position"].mean()
                
                # Teammate delta: positive means teammate is faster, negative means driver is faster
                deltas = d_grp["median_lap_ms"] - d_grp["teammate_median_lap_ms"]
                teammate_delta = deltas.mean() if not deltas.isna().all() else 0.0
                
                # Car telemetry stats (take mean across practice sessions)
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
                
        # 4. Process Qualifying Predictor Rows (Model 1)
        if q_sess_id and len(qualy_df) > 0:
            q_w_df = qualy_df[qualy_df["session_id"] == q_sess_id]
            for idx2, q_res in q_w_df.iterrows():
                drv = q_res["driver_id"]
                p_stats = driver_practice_stats.get(drv, {})
                
                # If no practice stats, fill with defaults
                if not p_stats and len(driver_practice_stats) > 0:
                    # Use mean of other drivers
                    p_stats = {k: np.mean([x[k] for x in driver_practice_stats.values() if x.get(k) is not None]) for k in driver_practice_stats[next(iter(driver_practice_stats))].keys()}
                
                # Historical driver stats BEFORE this weekend (to avoid leakage)
                historical_affinity = 11.0  # default
                historical_wet_exp = 11.0  # default
                
                if len(race_df) > 0:
                    # Filter race results for past weekends
                    past_weekends = weekends_df[weekends_df["date"] < w_date]["race_weekend_id"].tolist()
                    if past_weekends:
                        past_races = race_df[race_df["session_id"].isin(
                            sessions_df[sessions_df["race_weekend_id"].isin(past_weekends) & (sessions_df["session_type"] == "Race")]["session_id"]
                        )]
                        
                        # Calculate affinity (prior finishes at this circuit)
                        past_c_weekends = weekends_df[(weekends_df["date"] < w_date) & (weekends_df["circuit_id"] == c_id)]["race_weekend_id"].tolist()
                        if past_c_weekends:
                            past_c_races = race_df[race_df["session_id"].isin(
                                sessions_df[sessions_df["race_weekend_id"].isin(past_c_weekends) & (sessions_df["session_type"] == "Race")]["session_id"]
                            )]
                            drv_c_races = past_c_races[past_c_races["driver_id"] == drv]["position"].dropna()
                            if len(drv_c_races) > 0:
                                historical_affinity = drv_c_races.mean()
                                
                        # Calculate wet experience (prior finishes in wet races)
                        past_wet_sess = sessions_df[sessions_df["race_weekend_id"].isin(past_weekends) & (sessions_df["session_type"] == "Race") & (sessions_df["rainfall"] == 1)]["session_id"].tolist()
                        if past_wet_sess:
                            drv_wet_races = past_races[(past_races["session_id"].isin(past_wet_sess)) & (past_races["driver_id"] == drv)]["position"].dropna()
                            if len(drv_wet_races) > 0:
                                historical_wet_exp = drv_wet_races.mean()
                                
                row = {
                    "race_weekend_id": w_id,
                    "year": w_year,
                    "round": w_round,
                    "circuit_id": c_id,
                    "driver_id": drv,
                    # Track conditions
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
                    # Weather
                    "q_air_temp": q_air_temp,
                    "q_track_temp": q_track_temp,
                    "q_rainfall": q_rainfall,
                    "track_evolution": track_evolution,
                    # Practice Pace
                    **p_stats,
                    # Historical Context
                    "driver_track_affinity": historical_affinity,
                    "driver_wet_experience": historical_wet_exp,
                    # Target
                    "target_qualy_pos": q_res["position"]
                }
                qualy_rows.append(row)
                
        # 5. Process Race Predictor Rows (Model 2)
        if r_sess_id and len(race_df) > 0:
            r_w_df = race_df[race_df["session_id"] == r_sess_id]
            
            # Map qualifying results for this weekend
            q_res_by_drv = {}
            if q_sess_id and len(qualy_df) > 0:
                q_w_df = qualy_df[qualy_df["session_id"] == q_sess_id]
                for idx3, q_res in q_w_df.iterrows():
                    q_res_by_drv[q_res["driver_id"]] = {
                        "qualy_pos": q_res["position"],
                        "best_q_lap_ms": q_res["best_q_lap_ms"],
                        "q_car_straight_speed": q_res["car_straight_speed"],
                        "q_car_slow_corner_speed": q_res["car_slow_corner_speed"],
                        "q_car_medium_corner_speed": q_res["car_medium_corner_speed"],
                        "q_car_fast_corner_speed": q_res["car_fast_corner_speed"],
                        "q_car_ice_power": q_res["car_ice_power"],
                        "q_car_elec_power": q_res["car_elec_power"],
                        "q_car_downforce": q_res["car_downforce"]
                    }
                    
            # Compute teammate qualy lap time delta
            teammate_q_deltas = {}
            if q_res_by_drv:
                # Group by team
                team_q_laps = {}
                # Map driver to their team
                drv_teams = {}
                if len(fp_df) > 0 and len(fp_sess_ids) > 0:
                    fp_w_df = fp_df[fp_df["session_id"].isin(fp_sess_ids)]
                    # Query team names if possible, but we don't have team column in DB!
                    # Wait, let's map teammates using the free practice teammate median lap values
                    # Or simply group by the closest median times if needed, or query from FastF1
                    # Since we don't store team explicitly in Supabase, we can use teammate_median_lap_ms
                    # If teammate_median_lap_ms matches another driver's median_lap_ms, they are teammates!
                    # Let's write a simple teammate identification heuristic:
                    pass
                    
            for idx2, r_res in r_w_df.iterrows():
                drv = r_res["driver_id"]
                p_stats = driver_practice_stats.get(drv, {})
                q_stats = q_res_by_drv.get(drv, {})
                
                # Fill missing qualy stats
                if not q_stats:
                    q_stats = {
                        "qualy_pos": r_res["grid"] if r_res["grid"] > 0 else 20,
                        "best_q_lap_ms": None,
                        "q_car_straight_speed": p_stats.get("fp_car_straight_speed", 230.0),
                        "q_car_slow_corner_speed": p_stats.get("fp_car_slow_corner_speed", 90.0),
                        "q_car_medium_corner_speed": p_stats.get("fp_car_medium_corner_speed", 145.0),
                        "q_car_fast_corner_speed": p_stats.get("fp_car_fast_corner_speed", 240.0),
                        "q_car_ice_power": p_stats.get("fp_car_ice_power", 9.7),
                        "q_car_elec_power": p_stats.get("fp_car_elec_power", 9.7),
                        "q_car_downforce": p_stats.get("fp_car_downforce", 7.5)
                    }
                    
                # Calculate grid penalties: starting grid position minus qualifying position
                grid = r_res["grid"]
                grid_penalty = max(0, grid - q_stats["qualy_pos"])
                
                # Historical driver stats
                historical_affinity = 11.0
                historical_wet_exp = 11.0
                
                # Filter race results for past weekends
                past_weekends = weekends_df[weekends_df["date"] < w_date]["race_weekend_id"].tolist()
                if past_weekends:
                    past_races = race_df[race_df["session_id"].isin(
                        sessions_df[sessions_df["race_weekend_id"].isin(past_weekends) & (sessions_df["session_type"] == "Race")]["session_id"]
                    )]
                    
                    # Calculate affinity (prior finishes at this circuit)
                    past_c_weekends = weekends_df[(weekends_df["date"] < w_date) & (weekends_df["circuit_id"] == c_id)]["race_weekend_id"].tolist()
                    if past_c_weekends:
                        past_c_races = race_df[race_df["session_id"].isin(
                            sessions_df[sessions_df["race_weekend_id"].isin(past_c_weekends) & (sessions_df["session_type"] == "Race")]["session_id"]
                        )]
                        drv_c_races = past_c_races[past_c_races["driver_id"] == drv]["position"].dropna()
                        if len(drv_c_races) > 0:
                            historical_affinity = drv_c_races.mean()
                            
                    # Calculate wet experience (prior finishes in wet races)
                    past_wet_sess = sessions_df[sessions_df["race_weekend_id"].isin(past_weekends) & (sessions_df["session_type"] == "Race") & (sessions_df["rainfall"] == 1)]["session_id"].tolist()
                    if past_wet_sess:
                        drv_wet_races = past_races[(past_races["session_id"].isin(past_wet_sess)) & (past_races["driver_id"] == drv)]["position"].dropna()
                        if len(drv_wet_races) > 0:
                            historical_wet_exp = drv_wet_races.mean()
                            
                row = {
                    "race_weekend_id": w_id,
                    "year": w_year,
                    "round": w_round,
                    "circuit_id": c_id,
                    "driver_id": drv,
                    # Track conditions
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
                    # Weather
                    "r_air_temp": r_air_temp,
                    "r_track_temp": r_track_temp,
                    "r_rainfall": r_rainfall,
                    # Practice Pace
                    **p_stats,
                    # Qualifying result & telemetry
                    **{f"q_{k}": v for k, v in q_stats.items()},
                    # Grid penalty context
                    "grid_penalty": grid_penalty,
                    "starting_grid": grid,
                    # Historical Context
                    "driver_track_affinity": historical_affinity,
                    "driver_wet_experience": historical_wet_exp,
                    # Target
                    "target_race_pos": r_res["position"]
                }
                race_rows.append(row)
                
    qualy_features_df = pd.DataFrame(qualy_rows)
    race_features_df = pd.DataFrame(race_rows)
    
    # Save cache files
    os.makedirs("data", exist_ok=True)
    if len(qualy_features_df) > 0:
        qualy_features_df.to_csv("data/qualy_features.csv", index=False)
        logger.info(f"Saved qualy features dataset with shape: {qualy_features_df.shape}")
    if len(race_features_df) > 0:
        race_features_df.to_csv("data/race_features.csv", index=False)
        logger.info(f"Saved race features dataset with shape: {race_features_df.shape}")
        
    return qualy_features_df, race_features_df

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Extract F1 features from Supabase database.")
    parser.add_argument("--start-year", type=int, default=2021, help="Starting year for processing")
    parser.add_argument("--end-year", type=int, default=2026, help="Ending year for processing")
    args = parser.parse_args()
    
    build_features_dataset(args.start_year, args.end_year)
