import os
from supabase import create_client
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

_client = None

DRIVER_NORM_MAP = {
    "rus": "russell", "ant": "antonelli", "lec": "leclerc", "ham": "hamilton",
    "nor": "norris", "ves": "max_verstappen", "ver": "max_verstappen", "bea": "bearman",
    "lin": "arvid_lindblad", "lindblad": "arvid_lindblad", "bor": "bortoleto",
    "gas": "gasly", "oco": "ocon", "alb": "albon", "law": "lawson", "col": "colapinto",
    "sai": "sainz", "per": "perez", "str": "stroll", "alo": "alonso", "bot": "bottas",
    "had": "hadjar", "pia": "piastri", "hul": "hulkenberg", "tsu": "tsunoda",
    "zho": "zhou", "mag": "magnussen", "sar": "sargeant", "ric": "ricciardo",
    "crawford": "jak_crawford", "cra": "jak_crawford"
}

def normalize_driver_id(driver_id: str) -> str:
    """Normalizes short 3-letter codes to standard long driver_id names."""
    if not driver_id:
        return driver_id
    drv_lower = driver_id.lower().strip()
    return DRIVER_NORM_MAP.get(drv_lower, drv_lower)

def get_db_client():
    """Returns a singleton Supabase client instance."""
    global _client
    if _client is None:
        url = os.environ.get("SUPABASE_URL")
        key = os.environ.get("SUPABASE_KEY")
        if not url or not key:
            raise ValueError("SUPABASE_URL and SUPABASE_KEY must be set in the environment or .env file.")
        _client = create_client(url, key)
    return _client

def upsert_season(year: int, url: str):
    """Upserts a season record."""
    client = get_db_client()
    data = {"year": year, "url": url}
    return client.table("seasons").upsert(data, on_conflict="year").execute()

def upsert_circuit(circuit_id: str, name: str, country: str, track_length_km: float = None,
                   slow_corners: int = None, medium_corners: int = None, fast_corners: int = None,
                   straights_count: int = None, longest_straight_m: float = None,
                   downforce_level: str = None, tyre_stress_level: str = None,
                   traction_demand: str = None, braking_demand: str = None):
    """Upserts a circuit record."""
    client = get_db_client()
    data = {
        "circuit_id": circuit_id,
        "name": name,
        "country": country,
        "track_length_km": track_length_km,
        "slow_corners": slow_corners,
        "medium_corners": medium_corners,
        "fast_corners": fast_corners,
        "straights_count": straights_count,
        "longest_straight_m": longest_straight_m,
        "downforce_level": downforce_level,
        "tyre_stress_level": tyre_stress_level,
        "traction_demand": traction_demand,
        "braking_demand": braking_demand
    }
    # Remove None values so we don't overwrite existing columns with Nulls
    data = {k: v for k, v in data.items() if v is not None}
    return client.table("circuits").upsert(data, on_conflict="circuit_id").execute()

def upsert_race_weekend(race_weekend_id: int, year: int, round_num: int, circuit_id: str, name: str, date: str, time: str):
    """Upserts a race weekend record."""
    client = get_db_client()
    data = {
        "race_weekend_id": race_weekend_id,
        "year": year,
        "round": round_num,
        "circuit_id": circuit_id,
        "name": name,
        "date": date,
        "time": time
    }
    return client.table("race_weekends").upsert(data, on_conflict="race_weekend_id").execute()

def upsert_session(session_id: int, race_weekend_id: int, session_type: str, avg_track_temp: float = None, avg_air_temp: float = None, rainfall: int = None):
    """Upserts a session record."""
    client = get_db_client()
    data = {
        "session_id": session_id,
        "race_weekend_id": race_weekend_id,
        "session_type": session_type,
        "avg_track_temp": avg_track_temp,
        "avg_air_temp": avg_air_temp,
        "rainfall": rainfall
    }
    data = {k: v for k, v in data.items() if v is not None}
    return client.table("sessions").upsert(data, on_conflict="session_id").execute()

def upsert_driver(driver_id: str, code: str, forename: str, surname: str, nationality: str):
    """Upserts a driver record."""
    client = get_db_client()
    norm_id = normalize_driver_id(driver_id)
    data = {
        "driver_id": norm_id,
        "code": code,
        "forename": forename,
        "surname": surname,
        "nationality": nationality
    }
    # Avoid overwriting populated name fields with empty strings
    data = {k: v for k, v in data.items() if v is not None and v != ""}
    if "driver_id" not in data:
        data["driver_id"] = norm_id
    return client.table("drivers").upsert(data, on_conflict="driver_id").execute()

def upsert_free_practice(session_id: int, driver_id: str, data_dict: dict):
    """Upserts a free practice performance record."""
    client = get_db_client()
    norm_id = normalize_driver_id(driver_id)
    full_data = {
        "session_id": session_id,
        "driver_id": norm_id,
        **data_dict
    }
    return client.table("free_practice").upsert(full_data, on_conflict="session_id,driver_id").execute()

def upsert_qualifying_result(session_id: int, driver_id: str, data_dict: dict):
    """Upserts a qualifying result record."""
    client = get_db_client()
    norm_id = normalize_driver_id(driver_id)
    full_data = {
        "session_id": session_id,
        "driver_id": norm_id,
        **data_dict
    }
    return client.table("qualifying_results").upsert(full_data, on_conflict="session_id,driver_id").execute()

def upsert_race_result(session_id: int, driver_id: str, data_dict: dict):
    """Upserts a race result record."""
    client = get_db_client()
    norm_id = normalize_driver_id(driver_id)
    full_data = {
        "session_id": session_id,
        "driver_id": norm_id,
        **data_dict
    }
    return client.table("race_results").upsert(full_data, on_conflict="session_id,driver_id").execute()
