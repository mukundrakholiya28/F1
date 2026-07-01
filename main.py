import argparse
import sys
import logging

from data_extraction.ingest import ingest_session
from feature_engineering.extract_features import build_features_dataset
from model_training.train_qualy import train_qualy_model
from model_training.train_race import train_race_model
from inference.predict import predict_weekend
from mlops_orchestration.orchestrator import run_orchestrator

# Configure logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

def main():
    parser = argparse.ArgumentParser(
        description="F1 Race Winner Prediction System - End-to-End MLOps Pipeline CLI",
        formatter_class=argparse.RawDescriptionHelpFormatter
    )
    
    subparsers = parser.add_subparsers(dest="command", help="Available subcommands")
    
    # 1. Ingest command
    ingest_parser = subparsers.add_parser("ingest", help="Ingest session data from FastF1/OpenWeather and save to Supabase")
    ingest_parser.add_argument("--start-year", type=int, default=2026, help="Season start year")
    ingest_parser.add_argument("--end-year", type=int, default=2026, help="Season end year")
    ingest_parser.add_argument("--round", type=str, default=None, help="Round number (e.g. 7, 1-7, or 1,2,3)")
    ingest_parser.add_argument("--session", type=str, default=None, choices=["FP1", "FP2", "FP3", "Qualifying", "Race", "Sprint", "Sprint Shootout"], help="Session type")
    
    # 2. Extract Features command
    feat_parser = subparsers.add_parser("extract-features", help="Compile raw DB tables into unified feature CSV datasets")
    feat_parser.add_argument("--start-year", type=int, default=2021, help="Starting year")
    feat_parser.add_argument("--end-year", type=int, default=2026, help="Ending year")
    
    # 3. Train Qualy command
    subparsers.add_parser("train-qualy", help="Train the Qualifying Predictor (Model 1) using XGBRegressor")
    
    # 4. Train Race command
    subparsers.add_parser("train-race", help="Train the Race Standings Predictor (Model 2) using XGBRanker")
    
    # 5. Predict command
    predict_parser = subparsers.add_parser("predict", help="Predict qualifying and race results for a weekend")
    predict_parser.add_argument("--year", type=int, default=2026, help="Race season year")
    predict_parser.add_argument("--round", type=int, required=True, help="Round number")
    predict_parser.add_argument("--use-predicted-grid", action="store_true", help="Use predicted grid position instead of actual qualifying grid")
    
    # 6. Orchestrate command
    orch_parser = subparsers.add_parser("orchestrate", help="Run the calendar-driven orchestrator loop to ingest recently ended sessions")
    orch_parser.add_argument("--year", type=int, default=2026, help="Season year")
    orch_parser.add_argument("--force", action="store_true", help="Force re-ingest of all ended sessions")
    
    args = parser.parse_args()
    
    if not args.command:
        parser.print_help()
        sys.exit(1)
        
    try:
        if args.command == "ingest":
            logger.info(f"Ingesting data for range {args.start_year}-{args.end_year}...")
            # We can import and run the loop directly
            import fastf1
            for yr in range(args.start_year, args.end_year + 1):
                sched = fastf1.get_event_schedule(yr)
                if args.round is not None:
                    if "-" in str(args.round):
                        start_r, end_r = map(int, str(args.round).split("-"))
                        rounds = list(range(start_r, end_r + 1))
                    elif "," in str(args.round):
                        rounds = list(map(int, str(args.round).split(",")))
                    else:
                        rounds = [int(args.round)]
                else:
                    rounds = sorted(list(sched["RoundNumber"].unique()))
                rounds = [r for r in rounds if r > 0]
                for r_num in rounds:
                    event = sched[sched["RoundNumber"] == r_num].iloc[0]
                    fmt = event["EventFormat"]
                    if fmt == "testing": continue
                    if args.session:
                        sessions = [args.session]
                    else:
                        sessions = ["FP1", "Sprint Shootout", "Sprint", "Qualifying", "Race"] if fmt == "sprint_qualifying" else ["FP1", "FP2", "FP3", "Qualifying", "Race"]
                    for s_type in sessions:
                        try:
                            ingest_session(yr, r_num, s_type)
                        except Exception as e:
                            logger.error(f"Failed to ingest {yr} Round {r_num} [{s_type}]: {e}")
                            
        elif args.command == "extract-features":
            logger.info(f"Running feature engineering pipeline for range {args.start_year}-{args.end_year}...")
            build_features_dataset(args.start_year, args.end_year)
            
        elif args.command == "train-qualy":
            logger.info("Training Qualifying Model...")
            train_qualy_model()
            
        elif args.command == "train-race":
            logger.info("Training Race Model...")
            train_race_model()
            
        elif args.command == "predict":
            logger.info(f"Running predictions for {args.year} Round {args.round}...")
            predict_weekend(args.year, args.round, not args.use_predicted_grid)
            
        elif args.command == "orchestrate":
            logger.info(f"Running scheduler orchestrator for year {args.year}...")
            run_orchestrator(args.year, args.force)
            
    except Exception as e:
        logger.error(f"Command '{args.command}' failed: {e}", exc_info=True)
        sys.exit(1)

if __name__ == "__main__":
    main()
