import os
import logging
import argparse
from datetime import datetime, timezone, timedelta
import pandas as pd
import fastf1
from data_extraction.db_client import get_db_client
from data_extraction.ingest import ingest_session
from inference.predict import predict_weekend
from feature_engineering.extract_features import build_features_dataset
from model_training.train_qualy import train_qualy_model
from model_training.train_race import train_race_model

# Configure logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

# Map FastF1 scheduled session names to our database session_type codes
SESSION_NAME_MAP = {
    "Practice 1": "FP1",
    "Practice 2": "FP2",
    "Practice 3": "FP3",
    "Qualifying": "Qualifying",
    "Race": "Race",
    "Sprint": "Sprint",
    "Sprint Shootout": "Sprint Shootout",
    "Sprint Qualifying": "Sprint Shootout"
}

# Session Durations
SESSION_DURATIONS = {
    "FP1": timedelta(hours=1),
    "FP2": timedelta(hours=1),
    "FP3": timedelta(hours=1),
    "Sprint Shootout": timedelta(hours=1),
    "Sprint": timedelta(hours=1),
    "Qualifying": timedelta(hours=1.5),  # allow 90 mins for red flags
    "Race": timedelta(hours=3)          # allow 3 hours for race length
}

def run_orchestrator(year: int = 2026, force: bool = False):
    logger.info(f"=== Starting F1 Calendar-Driven Orchestrator for {year} ===")
    
    client = get_db_client()
    now_utc = datetime.now(timezone.utc)
    logger.info(f"Current UTC time: {now_utc.strftime('%Y-%m-%d %H:%M:%S')}")
    
    # 1. Fetch Schedule
    try:
        sched = fastf1.get_event_schedule(year)
    except Exception as e:
        logger.error(f"Failed to fetch schedule for year {year}: {e}")
        return
        
    # Query all ingested sessions to find gaps
    res_s = client.table("sessions").select("race_weekend_id, session_type").execute()
    ingested_sessions = set((r["race_weekend_id"], r["session_type"]) for r in res_s.data)
    
    # Loop over scheduled events
    for idx, event in sched.iterrows():
        round_num = event["RoundNumber"]
        if round_num == 0:  # Skip preseason testing
            continue
            
        event_name = event["EventName"]
        w_id = year * 100 + round_num
        
        # Scan through sessions 1 to 5
        for i in range(1, 6):
            s_name = event[f"Session{i}"]
            s_date_utc = event[f"Session{i}DateUtc"]
            
            if not s_name or pd.isna(s_date_utc):
                continue
                
            session_type = SESSION_NAME_MAP.get(s_name)
            if not session_type:
                logger.warning(f"Unknown session name scheduled: {s_name}")
                continue
                
            # Parse start time
            # FastF1 dates can be timestamps. Ensure timezone is UTC.
            if isinstance(s_date_utc, str):
                start_time = pd.to_datetime(s_date_utc).to_pydatetime().replace(tzinfo=timezone.utc)
            else:
                start_time = s_date_utc.to_pydatetime().replace(tzinfo=timezone.utc)
                
            duration = SESSION_DURATIONS.get(session_type, timedelta(hours=1))
            end_time = start_time + duration
            
            # Check if session has officially ended
            if end_time <= now_utc:
                # Session has ended! Check if ingested.
                session_key = (w_id, session_type)
                if session_key not in ingested_sessions or force:
                    action = "Ingesting (Forced)" if force else "Ingesting (Missing)"
                    logger.info(f"[{action}] {event_name} Round {round_num} - {session_type} (Ended: {end_time.strftime('%Y-%m-%d %H:%M:%S')} UTC)")
                    
                    try:
                        success = ingest_session(year, round_num, session_type)
                        if success:
                            # Add to tracking set
                            ingested_sessions.add(session_key)
                            
                            # If the session is Qualifying or Race, trigger feature extraction and model retraining
                            if session_type in ["Qualifying", "Race"]:
                                logger.info(f"{session_type} finished and ingested. Auto-triggering feature extraction and model retraining to keep models updated...")
                                try:
                                    build_features_dataset(start_year=2021, end_year=year)
                                    train_qualy_model()
                                    train_race_model()
                                    logger.info("Retraining completed successfully.")
                                except Exception as retrain_e:
                                    logger.error(f"Failed to auto-retrain models: {retrain_e}")

                            # If the session is Qualifying, trigger Race Prediction
                            if session_type == "Qualifying":
                                logger.info(f"Qualifying finished. Auto-triggering race standings prediction...")
                                try:
                                    # Use predicted grid as starting point
                                    predict_weekend(year, round_num, use_actual_grid=False)
                                except Exception as pred_e:
                                    logger.error(f"Failed to auto-trigger predictions: {pred_e}")
                                    
                            # If the session is Race, trigger final standings summary
                            if session_type == "Race":
                                logger.info(f"Race finished. Auto-triggering actual standings comparison...")
                                try:
                                    predict_weekend(year, round_num, use_actual_grid=True)
                                except Exception as pred_e:
                                    logger.error(f"Failed to auto-trigger results comparison: {pred_e}")
                        else:
                            logger.error(f"Failed to ingest session {session_key}")
                    except Exception as ing_e:
                        logger.error(f"Exception during ingestion of {session_key}: {ing_e}")
                else:
                    logger.debug(f"[Skipped] {event_name} Round {round_num} - {session_type} is already ingested.")
            else:
                # Session has not ended yet
                logger.debug(f"[Upcoming] {event_name} Round {round_num} - {session_type} starts at {start_time.strftime('%Y-%m-%d %H:%M:%S')} UTC")
                
    logger.info("=== Orchestrator Loop Completed ===")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Calendar-driven MLOps orchestrator for Formula 1 predictions.")
    parser.add_argument("--year", type=int, default=2026, help="Season year (e.g. 2026)")
    parser.add_argument("--force", action="store_true", help="Force ingestion of already ingested sessions")
    args = parser.parse_args()
    
    run_orchestrator(args.year, args.force)
