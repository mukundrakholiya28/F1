import os
import argparse
import logging
import requests
import numpy as np
import pandas as pd
import fastf1
from datetime import datetime, timezone
from data_extraction.db_client import (
    get_db_client,
    upsert_season,
    upsert_circuit,
    upsert_race_weekend,
    upsert_session,
    upsert_driver,
    upsert_free_practice,
    upsert_qualifying_result,
    upsert_race_result,
    normalize_driver_id
)

# Configure logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

# Configure FastF1 cache
FASTF1_CACHE_DIR = os.environ.get("FASTF1_CACHE_DIR", r"C:\Users\mukun\AppData\Local\Temp\fastf1")
if FASTF1_CACHE_DIR:
    fastf1.Cache.enable_cache(FASTF1_CACHE_DIR)
    logger.info(f"FastF1 cache enabled at: {FASTF1_CACHE_DIR}")

# Circuit metadata lookup mapping
CIRCUITS_METADATA = {
    "albert_park": {"name": "Albert Park Circuit", "country": "Australia", "track_length_km": 5.278, "slow_corners": 3, "medium_corners": 6, "fast_corners": 5, "straights_count": 4, "longest_straight_m": 800, "downforce_level": "Medium", "tyre_stress_level": "Medium", "traction_demand": "Medium", "braking_demand": "High"},
    "shanghai": {"name": "Shanghai International Circuit", "country": "China", "track_length_km": 5.451, "slow_corners": 4, "medium_corners": 7, "fast_corners": 5, "straights_count": 2, "longest_straight_m": 1170, "downforce_level": "High", "tyre_stress_level": "High", "traction_demand": "High", "braking_demand": "Medium"},
    "suzuka": {"name": "Suzuka International Racing Course", "country": "Japan", "track_length_km": 5.807, "slow_corners": 2, "medium_corners": 7, "fast_corners": 9, "straights_count": 2, "longest_straight_m": 650, "downforce_level": "High", "tyre_stress_level": "High", "traction_demand": "Medium", "braking_demand": "Low"},
    "miami": {"name": "Miami International Autodrome", "country": "USA", "track_length_km": 5.412, "slow_corners": 5, "medium_corners": 7, "fast_corners": 7, "straights_count": 3, "longest_straight_m": 1280, "downforce_level": "Medium", "tyre_stress_level": "Medium", "traction_demand": "High", "braking_demand": "High"},
    "catalunya": {"name": "Circuit de Barcelona-Catalunya", "country": "Spain", "track_length_km": 4.657, "slow_corners": 3, "medium_corners": 6, "fast_corners": 5, "straights_count": 2, "longest_straight_m": 1040, "downforce_level": "High", "tyre_stress_level": "High", "traction_demand": "High", "braking_demand": "Medium"},
    "monaco": {"name": "Circuit de Monaco", "country": "Monaco", "track_length_km": 3.337, "slow_corners": 11, "medium_corners": 6, "fast_corners": 2, "straights_count": 1, "longest_straight_m": 510, "downforce_level": "Maximum", "tyre_stress_level": "Low", "traction_demand": "Maximum", "braking_demand": "Medium"},
    "gilles_villeneuve": {"name": "Circuit Gilles Villeneuve", "country": "Canada", "track_length_km": 4.361, "slow_corners": 4, "medium_corners": 6, "fast_corners": 4, "straights_count": 3, "longest_straight_m": 1040, "downforce_level": "Low", "tyre_stress_level": "Medium", "traction_demand": "High", "braking_demand": "Maximum"},
    "red_bull_ring": {"name": "Red Bull Ring", "country": "Austria", "track_length_km": 4.318, "slow_corners": 3, "medium_corners": 3, "fast_corners": 4, "straights_count": 3, "longest_straight_m": 800, "downforce_level": "Medium", "tyre_stress_level": "Low", "traction_demand": "High", "braking_demand": "Maximum"},
    "silverstone": {"name": "Silverstone Circuit", "country": "UK", "track_length_km": 5.891, "slow_corners": 2, "medium_corners": 6, "fast_corners": 10, "straights_count": 3, "longest_straight_m": 770, "downforce_level": "High", "tyre_stress_level": "Maximum", "traction_demand": "Medium", "braking_demand": "Low"},
    "hungaroring": {"name": "Hungaroring", "country": "Hungary", "track_length_km": 4.381, "slow_corners": 6, "medium_corners": 6, "fast_corners": 2, "straights_count": 2, "longest_straight_m": 790, "downforce_level": "Maximum", "tyre_stress_level": "Medium", "traction_demand": "High", "braking_demand": "High"},
    "spa": {"name": "Circuit de Spa-Francorchamps", "country": "Belgium", "track_length_km": 7.004, "slow_corners": 3, "medium_corners": 8, "fast_corners": 8, "straights_count": 3, "longest_straight_m": 2000, "downforce_level": "Medium", "tyre_stress_level": "High", "traction_demand": "Medium", "braking_demand": "Medium"},
    "zandvoort": {"name": "Circuit Zandvoort", "country": "Netherlands", "track_length_km": 4.259, "slow_corners": 4, "medium_corners": 5, "fast_corners": 5, "straights_count": 2, "longest_straight_m": 680, "downforce_level": "High", "tyre_stress_level": "High", "traction_demand": "High", "braking_demand": "Medium"},
    "monza": {"name": "Autodromo Nazionale Monza", "country": "Italy", "track_length_km": 5.793, "slow_corners": 3, "medium_corners": 3, "fast_corners": 5, "straights_count": 4, "longest_straight_m": 1120, "downforce_level": "Minimum", "tyre_stress_level": "Medium", "traction_demand": "Medium", "braking_demand": "Maximum"},
    "baku": {"name": "Baku City Circuit", "country": "Azerbaijan", "track_length_km": 6.003, "slow_corners": 10, "medium_corners": 8, "fast_corners": 2, "straights_count": 2, "longest_straight_m": 2200, "downforce_level": "Low", "tyre_stress_level": "Medium", "traction_demand": "High", "braking_demand": "Maximum"},
    "singapore": {"name": "Marina Bay Street Circuit", "country": "Singapore", "track_length_km": 4.940, "slow_corners": 9, "medium_corners": 8, "fast_corners": 2, "straights_count": 3, "longest_straight_m": 800, "downforce_level": "Maximum", "tyre_stress_level": "Medium", "traction_demand": "Maximum", "braking_demand": "Maximum"},
    "americas": {"name": "Circuit of the Americas", "country": "USA", "track_length_km": 5.513, "slow_corners": 7, "medium_corners": 5, "fast_corners": 8, "straights_count": 2, "longest_straight_m": 1200, "downforce_level": "High", "tyre_stress_level": "High", "traction_demand": "High", "braking_demand": "High"},
    "hermanos_rodriguez": {"name": "Autódromo Hermanos Rodríguez", "country": "Mexico", "track_length_km": 4.304, "slow_corners": 6, "medium_corners": 6, "fast_corners": 5, "straights_count": 3, "longest_straight_m": 1200, "downforce_level": "Medium", "tyre_stress_level": "Medium", "traction_demand": "High", "braking_demand": "Maximum"},
    "interlagos": {"name": "Autódromo José Carlos Pace", "country": "Brazil", "track_length_km": 4.309, "slow_corners": 6, "medium_corners": 5, "fast_corners": 4, "straights_count": 3, "longest_straight_m": 650, "downforce_level": "High", "tyre_stress_level": "Medium", "traction_demand": "High", "braking_demand": "Medium"},
    "vegas": {"name": "Las Vegas Strip Street Circuit", "country": "USA", "track_length_km": 6.201, "slow_corners": 6, "medium_corners": 5, "fast_corners": 5, "straights_count": 4, "longest_straight_m": 1900, "downforce_level": "Medium", "tyre_stress_level": "Medium", "traction_demand": "Medium", "braking_demand": "Medium"},
    "lusail": {"name": "Lusail International Circuit", "country": "Qatar", "track_length_km": 5.419, "slow_corners": 1, "medium_corners": 5, "fast_corners": 10, "straights_count": 1, "longest_straight_m": 1068, "downforce_level": "High", "tyre_stress_level": "High", "traction_demand": "Medium", "braking_demand": "Medium"},
    "yas_marina": {"name": "Yas Marina Circuit", "country": "Abu Dhabi", "track_length_km": 5.281, "slow_corners": 5, "medium_corners": 8, "fast_corners": 3, "straights_count": 2, "longest_straight_m": 1140, "downforce_level": "High", "tyre_stress_level": "Medium", "traction_demand": "Medium", "braking_demand": "High"},
    "imola": {"name": "Autodromo Enzo e Dino Ferrari", "country": "Italy", "track_length_km": 4.909, "slow_corners": 4, "medium_corners": 8, "fast_corners": 7, "straights_count": 1, "longest_straight_m": 600, "downforce_level": "High", "tyre_stress_level": "High", "traction_demand": "High", "braking_demand": "High"},
    "madring": {"name": "Madrid Circuit", "country": "Spain", "track_length_km": 5.000, "slow_corners": 6, "medium_corners": 6, "fast_corners": 4, "straights_count": 3, "longest_straight_m": 900, "downforce_level": "Medium", "tyre_stress_level": "Medium", "traction_demand": "Medium", "braking_demand": "Medium"}
}

CIRCUITS_COORDS = {
    "albert_park": (-37.8497, 144.968),
    "shanghai": (31.3389, 121.22),
    "suzuka": (34.8431, 136.541),
    "miami": (25.9581, -80.2389),
    "catalunya": (41.57, 2.2611),
    "monaco": (43.7347, 7.4206),
    "gilles_villeneuve": (45.5005, -73.5225),
    "red_bull_ring": (47.2197, 14.7647),
    "silverstone": (52.0786, -1.0169),
    "hungaroring": (47.5832, 19.2505),
    "spa": (50.4372, 5.9714),
    "zandvoort": (52.3888, 4.5409),
    "monza": (45.6156, 9.2811),
    "baku": (40.3725, 49.8533),
    "singapore": (1.2914, 103.864),
    "americas": (30.1328, -97.6411),
    "hermanos_rodriguez": (19.4042, -99.0907),
    "interlagos": (-23.7036, -46.6997),
    "vegas": (36.1147, -115.1728),
    "lusail": (25.49, 51.4542),
    "yas_marina": (24.4672, 54.6031),
    "imola": (44.3439, 11.7167),
    "madring": (40.4168, -3.7038)
}

def fetch_openweather_data(lat: float, lon: float):
    """Fetches real-time weather data from OpenWeather Map API if API key exists."""
    api_key = os.environ.get("OPENWEATHER_API_KEY")
    if not api_key:
        return None
    url = f"https://api.openweathermap.org/data/2.5/weather?lat={lat}&lon={lon}&appid={api_key}&units=metric"
    try:
        res = requests.get(url, timeout=5)
        if res.status_code == 200:
            data = res.json()
            temp = data.get("main", {}).get("temp")
            weather_main = data.get("weather", [{}])[0].get("main", "").lower()
            rainfall = 1 if "rain" in weather_main or "drizzle" in weather_main or "thunderstorm" in weather_main else 0
            logger.info(f"Successfully fetched OpenWeather data: temp={temp}, rainfall={rainfall}")
            return {"temp": temp, "rainfall": rainfall}
        else:
            logger.warning(f"OpenWeather API returned status code {res.status_code}")
    except Exception as e:
        logger.warning(f"Failed to fetch OpenWeather data: {e}")
    return None

def get_driver_id_map():
    """Queries existing drivers from the database to map code/names to driver_id."""
    client = get_db_client()
    res = client.table("drivers").select("*").execute()
    code_map = {}
    name_map = {}
    for row in res.data:
        did = row["driver_id"]
        code = row.get("code")
        forename = row.get("forename", "")
        surname = row.get("surname", "")
        if code:
            code_map[code.upper()] = did
        if surname:
            name_map[surname.lower()] = did
            full = f"{forename} {surname}".strip().lower()
            name_map[full] = did
            
    # Add common historical aliases manually just in case
    aliases = {
        "VER": "max_verstappen", "HAM": "hamilton", "LEC": "leclerc", "NOR": "norris",
        "SAI": "sainz", "PIA": "piastri", "RUS": "russell", "ALO": "alonso",
        "PER": "perez", "STR": "stroll", "GAS": "gasly", "OCO": "ocon",
        "ALB": "albon", "TSU": "tsunoda", "BOT": "bottas", "ZHO": "zhou",
        "MAG": "magnussen", "HUL": "hulkenberg", "SAR": "sargeant", "RIC": "ricciardo",
        "LAW": "lawson", "BEA": "bearman", "COL": "colapinto", "ANT": "antonelli",
        "BOR": "bortoleto", "HAD": "hadjar", "LIN": "arvid_lindblad"
    }
    for code, did in aliases.items():
        if code not in code_map:
            code_map[code] = did
            
    return code_map, name_map

def get_db_driver_ids():
    """Queries existing driver IDs from the database."""
    client = get_db_client()
    res = client.table("drivers").select("driver_id").execute()
    return {row["driver_id"] for row in res.data}

def resolve_driver_id(driver_code, full_name, code_map, name_map, db_driver_ids):
    """Resolves driver code / name to a database driver_id, creating one if not exists."""
    code = driver_code.upper()
    resolved_id = None
    
    if code in code_map:
        resolved_id = code_map[code]
    elif full_name and full_name.lower().strip() not in ["none", "none none"] and full_name.lower().strip() in name_map:
        resolved_id = name_map[full_name.lower().strip()]
    else:
        full = full_name.lower().strip() if full_name else ""
        if full and full not in ["none", "none none"]:
            last_name = full.split(" ")[-1]
            if last_name in name_map:
                resolved_id = name_map[last_name]
                
    if not resolved_id:
        aliases = {
            "VER": "max_verstappen", "HAM": "hamilton", "LEC": "leclerc", "NOR": "norris",
            "SAI": "sainz", "PIA": "piastri", "RUS": "russell", "ALO": "alonso",
            "PER": "perez", "STR": "stroll", "GAS": "gasly", "OCO": "ocon",
            "ALB": "albon", "TSU": "tsunoda", "BOT": "bottas", "ZHO": "zhou",
            "MAG": "magnussen", "HUL": "hulkenberg", "SAR": "sargeant", "RIC": "ricciardo",
            "LAW": "lawson", "BEA": "bearman", "COL": "colapinto", "ANT": "antonelli",
            "BOR": "bortoleto", "HAD": "hadjar", "LIN": "arvid_lindblad"
        }
        if code in aliases:
            resolved_id = aliases[code]
        else:
            full = full_name.lower().strip() if full_name else ""
            if full and full not in ["none", "none none"]:
                last_name = full.split(" ")[-1]
                resolved_id = last_name.replace(" ", "_")
            else:
                resolved_id = f"driver_{code.lower()}"
                
    # Normalize resolved_id to standard driver_id name
    resolved_id = normalize_driver_id(resolved_id)
    
    # Check if the driver record is in the database. If not, insert it!
    if resolved_id not in db_driver_ids:
        # Check for canonical names if input name is missing or placeholder "None"
        CANONICAL_NAMES = {
            "VER": ("Max", "Verstappen"),
            "HAM": ("Lewis", "Hamilton"),
            "LEC": ("Charles", "Leclerc"),
            "NOR": ("Lando", "Norris"),
            "SAI": ("Carlos", "Sainz"),
            "PIA": ("Oscar", "Piastri"),
            "RUS": ("George", "Russell"),
            "ALO": ("Fernando", "Alonso"),
            "PER": ("Sergio", "Perez"),
            "STR": ("Lance", "Stroll"),
            "GAS": ("Pierre", "Gasly"),
            "OCO": ("Esteban", "Ocon"),
            "ALB": ("Alexander", "Albon"),
            "TSU": ("Yuki", "Tsunoda"),
            "BOT": ("Valtteri", "Bottas"),
            "ZHO": ("Guanyu", "Zhou"),
            "MAG": ("Kevin", "Magnussen"),
            "HUL": ("Nico", "Hulkenberg"),
            "SAR": ("Logan", "Sargeant"),
            "RIC": ("Daniel", "Ricciardo"),
            "LAW": ("Liam", "Lawson"),
            "BEA": ("Oliver", "Bearman"),
            "COL": ("Franco", "Colapinto"),
            "ANT": ("Kimi", "Antonelli"),
            "BOR": ("Gabriel", "Bortoleto"),
            "HAD": ("Isack", "Hadjar"),
            "LIN": ("Arvid", "Lindblad")
        }
        
        full_clean = full_name.strip() if full_name else ""
        if not full_clean or full_clean.lower() in ["none", "none none"]:
            if code in CANONICAL_NAMES:
                forename, surname = CANONICAL_NAMES[code]
                full_clean = f"{forename} {surname}"
            else:
                forename, surname = "", code
                full_clean = code
        else:
            parts = full_clean.split(" ")
            forename = parts[0] if len(parts) > 1 else ""
            surname = " ".join(parts[1:]) if len(parts) > 1 else parts[0]
            
        logger.info(f"Creating missing driver record for {full_clean} ({driver_code}) with ID {resolved_id}")
        try:
            upsert_driver(resolved_id, driver_code, forename, surname, "Unknown")
            db_driver_ids.add(resolved_id)
            code_map[code] = resolved_id
            name_map[full_clean.lower()] = resolved_id
        except Exception as e:
            logger.error(f"Failed to insert driver {resolved_id}: {e}")
            
    return resolved_id

def clean_circuit_id(circuit_name: str) -> str:
    """Normalizes FastF1 circuit name to fit database circuit_id values."""
    name = circuit_name.lower()
    if "melbourne" in name or "australian" in name:
        return "albert_park"
    if "shanghai" in name or "chinese" in name:
        return "shanghai"
    if "suzuka" in name or "japanese" in name:
        return "suzuka"
    if "miami" in name:
        return "miami"
    if "barcelona" in name or "catalunya" in name or "spanish" in name:
        # Match database round 7 and round 14 naming
        if "barcelona" in name:
            return "catalunya"
        return "catalunya"
    if "monaco" in name:
        return "monaco"
    if "montreal" in name or "gilles" in name or "canadian" in name:
        return "gilles_villeneuve"
    if "spielberg" in name or "austrian" in name or "red bull" in name:
        return "red_bull_ring"
    if "silverstone" in name or "british" in name:
        return "silverstone"
    if "budapest" in name or "hungaroring" in name or "hungarian" in name:
        return "hungaroring"
    if "spa" in name or "belgian" in name:
        return "spa"
    if "zandvoort" in name or "dutch" in name:
        return "zandvoort"
    if "monza" in name or "italian" in name:
        return "monza"
    if "baku" in name or "azerbaijan" in name:
        return "baku"
    if "singapore" in name or "marina bay" in name:
        return "singapore"
    if "austin" in name or "americas" in name:
        return "americas"
    if "mexico" in name or "hermanos" in name:
        return "hermanos_rodriguez"
    if "sao paulo" in name or "interlagos" in name or "brazilian" in name:
        return "interlagos"
    if "las vegas" in name or "vegas" in name:
        return "vegas"
    if "lusail" in name or "qatar" in name:
        return "lusail"
    if "yas marina" in name or "abu dhabi" in name:
        return "yas_marina"
    if "imola" in name or "emilia" in name:
        return "imola"
    if "madrid" in name:
        return "madring"
    
    # Generic fallback
    return name.replace(" ", "_").replace("-", "_")

def estimate_telemetry_features(telemetry, is_2026=False, team_name=None):
    """Physically models and estimates telemetry features."""
    if telemetry is None or len(telemetry) < 10:
        # Defaults
        return {
            'car_ice_power': 9.7 if not is_2026 else (9.7 if not team_name else 9.7),
            'car_elec_power': 9.7,
            'car_downforce': 7.5,
            'car_straight_speed': 230.0,
            'car_slow_corner_speed': 90.0,
            'car_medium_corner_speed': 145.0,
            'car_fast_corner_speed': 240.0
        }
        
    speed = telemetry['Speed'].values
    speed_ms = speed / 3.6
    
    # Calculate time differences
    time_secs = telemetry['Time'].dt.total_seconds().values
    dt = np.diff(time_secs)
    dt = np.insert(dt, 0, 0.1)
    dt = np.where(dt <= 0, 0.1, dt)
    
    # Longitudinal acceleration
    a_long = np.gradient(speed_ms, time_secs)
    
    # Curvature and lateral acceleration
    a_lat = np.zeros(len(telemetry))
    if 'X' in telemetry.columns and 'Y' in telemetry.columns:
        try:
            x = telemetry['X'].values
            y = telemetry['Y'].values
            dx = np.gradient(x, time_secs)
            dy = np.gradient(y, time_secs)
            d2x = np.gradient(dx, time_secs)
            d2y = np.gradient(dy, time_secs)
            
            denom = (dx**2 + dy**2)**1.5
            denom = np.where(denom < 1e-4, 1e-4, denom)
            curvature = np.abs(dx * d2y - dy * d2x) / denom
            a_lat = (speed_ms**2) * curvature
            a_lat = np.clip(a_lat, 0, 60)
        except Exception as e:
            logger.debug(f"Failed to calculate lateral acceleration: {e}")
            
    throttle = telemetry['Throttle'].values if 'Throttle' in telemetry.columns else np.ones(len(telemetry))*100
    brake = telemetry['Brake'].values if 'Brake' in telemetry.columns else np.zeros(len(telemetry))
    
    # Straight speed: Throttle > 95%, Brake == 0
    straight_mask = (throttle > 95) & (brake == 0)
    if np.sum(straight_mask) > 0:
        straight_speed = np.percentile(speed[straight_mask], 90)
    else:
        straight_speed = np.max(speed)
        
    # Cornering speed masks
    corner_mask = (brake == 1) | (throttle < 80)
    slow_mask = corner_mask & (speed < 120)
    slow_speed = np.mean(speed[slow_mask]) if np.sum(slow_mask) > 0 else (np.mean(speed[speed < 120]) if np.sum(speed < 120) > 0 else 90.0)
    
    med_mask = corner_mask & (speed >= 120) & (speed < 200)
    med_speed = np.mean(speed[med_mask]) if np.sum(med_mask) > 0 else (np.mean(speed[(speed >= 120) & (speed < 200)]) if np.sum((speed >= 120) & (speed < 200)) > 0 else 145.0)
    
    fast_mask = corner_mask & (speed >= 200) & (speed < 260)
    fast_speed = np.mean(speed[fast_mask]) if np.sum(fast_mask) > 0 else (np.mean(speed[(speed >= 200) & (speed < 260)]) if np.sum((speed >= 200) & (speed < 260)) > 0 else 235.0)
    
    # Power estimations (simplified vehicle dynamics)
    m = 800
    rho = 1.2
    c_da = 1.5
    f_rr = 0.015
    g = 9.81
    
    f_drag = 0.5 * rho * c_da * (speed_ms**2)
    f_rr_force = f_rr * m * g
    p_total_w = (m * np.maximum(0, a_long) + f_drag + f_rr_force) * speed_ms
    p_total_hp = p_total_w / 745.7
    
    bat_max_hp = 470.0 if is_2026 else 160.0
    p_battery_hp = np.zeros(len(telemetry))
    accel_mask = (throttle > 95) & (brake == 0) & (a_long > 0)
    
    for i in range(len(telemetry)):
        if accel_mask[i]:
            v = speed[i]
            if v < 280:
                p_battery_hp[i] = bat_max_hp
            elif v < 330:
                p_battery_hp[i] = bat_max_hp * (330 - v) / (330 - 280)
            else:
                p_battery_hp[i] = 0
                
    p_ice_hp = np.maximum(0, p_total_hp - p_battery_hp)
    
    full_accel_points = (throttle > 95) & (brake == 0)
    if np.sum(full_accel_points) > 5:
        peak_ice = np.percentile(p_ice_hp[full_accel_points], 90)
        peak_elec = np.percentile(p_battery_hp[full_accel_points], 90)
    else:
        peak_ice = 750.0
        peak_elec = 150.0
        
    high_speed_corners = (speed >= 180) & corner_mask
    avg_lat_g = np.mean(a_lat[high_speed_corners]) / 9.81 if np.sum(high_speed_corners) > 0 else 2.5
    
    car_downforce = 7.0 + 3.0 * np.clip((avg_lat_g - 1.5) / 2.5, 0, 1)
    car_ice_power = 8.5 + 1.5 * np.clip((peak_ice - 600) / 250, 0, 1)
    car_elec_power = 8.5 + 1.5 * np.clip((peak_elec - 100) / 370, 0, 1)
    
    # Overwrite with 2026 official ratings if team mapping exists
    if is_2026 and team_name:
        team_ratings = {
            'McLaren': (9.7, 9.7, 9.9),
            'Ferrari': (9.8, 9.6, 9.7),
            'Mercedes': (9.7, 9.7, 9.2),
            'Red Bull Racing': (9.7, 9.7, 7.5),
            'Aston Martin': (9.7, 9.7, 7.5),
            'Audi': (9.7, 9.7, 7.5),
            'Cadillac': (9.7, 9.7, 7.5),
            'Haas F1 Team': (9.8, 9.6, 7.8),
            'Racing Bulls': (9.8, 9.9, 7.7),
            'Alpine': (8.8, 9.0, 7.2),
            'Williams': (9.7, 9.7, 7.4)
        }
        # Try finding partial matching for team names
        matched_specs = None
        for tname, specs in team_ratings.items():
            if tname.lower() in team_name.lower() or team_name.lower() in tname.lower():
                matched_specs = specs
                break
        if matched_specs:
            car_ice_power, car_elec_power, car_downforce = matched_specs
            
    return {
        'car_ice_power': float(np.round(car_ice_power, 2)),
        'car_elec_power': float(np.round(car_elec_power, 2)),
        'car_downforce': float(np.round(car_downforce, 2)),
        'car_straight_speed': float(np.round(straight_speed, 2)),
        'car_slow_corner_speed': float(np.round(slow_speed, 2)),
        'car_medium_corner_speed': float(np.round(med_speed, 2)),
        'car_fast_corner_speed': float(np.round(fast_speed, 2))
    }

def get_or_create_db_session(race_weekend_id: int, session_type: str, avg_track_temp: float, avg_air_temp: float, rainfall: int):
    """Checks if session exists in DB, updates weather parameters, or inserts a new session."""
    client = get_db_client()
    res = client.table("sessions").select("session_id").eq("race_weekend_id", race_weekend_id).eq("session_type", session_type).execute()
    if res.data:
        session_id = res.data[0]["session_id"]
        # Update existing session weather data
        upsert_session(session_id, race_weekend_id, session_type, avg_track_temp, avg_air_temp, rainfall)
        return session_id
    else:
        # Insert a dummy session ID or let DB generate it.
        # To get generated ID, we can do upsert with session_id omitted (which triggers insert)
        res_ins = client.table("sessions").insert({
            "race_weekend_id": race_weekend_id,
            "session_type": session_type,
            "avg_track_temp": avg_track_temp,
            "avg_air_temp": avg_air_temp,
            "rainfall": rainfall
        }).execute()
        return res_ins.data[0]["session_id"]

def ingest_session(year: int, round_num: int, session_type: str):
    """Downloads data using FastF1, processes telemetry, and saves it to Supabase."""
    logger.info(f"--- Starting Ingestion: {year} Round {round_num} [{session_type}] ---")
    
    # Map friendly session types to FastF1 names
    # e.g., 'FP1' -> '1', 'FP2' -> '2', 'FP3' -> '3', 'Qualifying' -> 'Q', 'Race' -> 'R'
    session_map = {"FP1": "1", "FP2": "2", "FP3": "3", "Qualifying": "Q", "Race": "R", "Sprint": "S", "Sprint Shootout": "SS"}
    f1_sess_type = session_map.get(session_type, session_type)
    
    try:
        session = fastf1.get_session(year, round_num, f1_sess_type)
        session.load()
    except Exception as e:
        logger.error(f"Failed to load session in FastF1: {e}")
        return False
        
    # Extract circuit data
    f1_circuit_name = session.event.get("OfficialEventName", session.event.get("EventName", "Unknown Circuit"))
    circuit_id = clean_circuit_id(session.event["EventName"])
    logger.info(f"Resolved circuit_id: {circuit_id} for circuit: {f1_circuit_name}")
    
    # Upsert Season
    upsert_season(year, f"https://en.wikipedia.org/wiki/{year}_Formula_One_World_Championship")
    
    # Upsert Circuit
    circuit_meta = CIRCUITS_METADATA.get(circuit_id, {
        "name": f1_circuit_name,
        "country": session.event.get("Country", "Unknown"),
        "track_length_km": None
    })
    upsert_circuit(
        circuit_id,
        name=circuit_meta["name"],
        country=circuit_meta["country"],
        track_length_km=circuit_meta.get("track_length_km"),
        slow_corners=circuit_meta.get("slow_corners"),
        medium_corners=circuit_meta.get("medium_corners"),
        fast_corners=circuit_meta.get("fast_corners"),
        straights_count=circuit_meta.get("straights_count"),
        longest_straight_m=circuit_meta.get("longest_straight_m"),
        downforce_level=circuit_meta.get("downforce_level"),
        tyre_stress_level=circuit_meta.get("tyre_stress_level"),
        traction_demand=circuit_meta.get("traction_demand"),
        braking_demand=circuit_meta.get("braking_demand")
    )
    
    # Upsert Race Weekend
    race_weekend_id = year * 100 + round_num
    weekend_name = session.event["EventName"]
    # Convert dates to string format 'YYYY-MM-DD'
    weekend_date_str = session.event["EventDate"].strftime("%Y-%m-%d") if isinstance(session.event["EventDate"], datetime) else str(session.event["EventDate"])[:10]
    weekend_time_str = "13:00:00"  # default
    upsert_race_weekend(
        race_weekend_id,
        year=year,
        round_num=round_num,
        circuit_id=circuit_id,
        name=weekend_name,
        date=weekend_date_str,
        time=weekend_time_str
    )
    
    # Fetch Weather data
    avg_track_temp = 30.0
    avg_air_temp = 20.0
    rainfall = 0
    
    # Try OpenWeather API first if coordinates are available
    coords = CIRCUITS_COORDS.get(circuit_id)
    ow_data = None
    if coords:
        ow_data = fetch_openweather_data(coords[0], coords[1])
        
    if ow_data:
        avg_air_temp = ow_data["temp"]
        rainfall = ow_data["rainfall"]
        # Approximate track temp based on air temp under sun (add 15 degrees if dry, 2 degrees if wet)
        avg_track_temp = avg_air_temp + (2.0 if rainfall == 1 else 15.0)
    elif session.weather_data is not None and len(session.weather_data) > 0:
        avg_track_temp = float(session.weather_data["TrackTemp"].mean())
        avg_air_temp = float(session.weather_data["AirTemp"].mean())
        # Rainfall is 1 if any record shows Rainfall = True
        rainfall = 1 if session.weather_data["Rainfall"].any() else 0
        
    logger.info(f"Session Weather: track_temp={avg_track_temp:.1f}°C, air_temp={avg_air_temp:.1f}°C, rain={rainfall}")
    
    # Upsert/Resolve Session ID
    db_session_id = get_or_create_db_session(race_weekend_id, session_type, avg_track_temp, avg_air_temp, rainfall)
    logger.info(f"Database session_id resolved: {db_session_id}")
    
    # Resolve drivers mapper
    code_map, name_map = get_driver_id_map()
    db_driver_ids = get_db_driver_ids()
    
    # Process Laps and Results based on Session Type
    is_2026 = (year == 2026)
    
    # Verify driver list
    if len(session.drivers) == 0:
        logger.warning(f"No driver data found for session {session_type}.")
        return False
        
    laps_df = session.laps
    
    # We clean track limit deletions by checking the 'Deleted' column
    if "Deleted" in laps_df.columns:
        logger.info(f"Removing {laps_df['Deleted'].sum()} deleted laps due to track limit violations.")
        laps_df = laps_df[laps_df["Deleted"] == False]
        
    if len(laps_df) == 0:
        logger.warning("No valid laps remaining after cleaning deleted/invalid laps!")
        
    # Helper to calculate teammate median pace
    def get_teammate_median_lap_ms(driver_code, driver_team):
        if len(laps_df) == 0:
            return None
        teammate_laps = laps_df[(laps_df["Team"] == driver_team) & (laps_df["Driver"] != driver_code) & (laps_df["IsAccurate"] == True)]
        if len(teammate_laps) > 0:
            return teammate_laps["LapTime"].median().total_seconds() * 1000
        return None

    # Load results/standings depending on session type
    if session_type in ["FP1", "FP2", "FP3", "Sprint Shootout"]:
        logger.info(f"Processing practice session {session_type} pacings...")
        for driver_code in session.drivers:
            drv_info = session.get_driver(driver_code)
            drv_abbr = drv_info.get("Abbreviation", driver_code)
            drv_name = drv_info["FullName"]
            team_name = drv_info["TeamName"]
            driver_id = resolve_driver_id(drv_abbr, drv_name, code_map, name_map, db_driver_ids)
            
            driver_laps = laps_df[laps_df["Driver"] == driver_code]
            laps_run = len(driver_laps)
            
            # Compute pace metrics from accurate laps
            accurate_laps = driver_laps[driver_laps["IsAccurate"] == True]
            if len(accurate_laps) > 0:
                fastest_lap_ms = accurate_laps["LapTime"].min().total_seconds() * 1000
                median_lap_ms = accurate_laps["LapTime"].median().total_seconds() * 1000
                avg_lap_ms = accurate_laps["LapTime"].mean().total_seconds() * 1000
            else:
                fastest_lap_ms = None
                median_lap_ms = None
                avg_lap_ms = None
                
            teammate_median_lap_ms = get_teammate_median_lap_ms(driver_code, team_name)
            
            # Determine practice position
            # Practice position can be determined by ranking the fastest laps of all drivers
            # FastF1 results might have it, or we can compute it
            # Let's read from session results if available, or compute from fastest lap
            # FastF1 session.results has Classification / Position
            position = 20  # default
            try:
                results_row = session.results[session.results["DriverNumber"] == driver_code]
                if not results_row.empty:
                    position = int(results_row.iloc[0]["Position"])
            except:
                pass
                
            # Telemetry features from fastest lap
            tel_features = {}
            if len(accurate_laps) > 0:
                try:
                    fastest_lap_obj = accurate_laps.pick_fastest()
                    tel = fastest_lap_obj.get_telemetry()
                    tel_features = estimate_telemetry_features(tel, is_2026, team_name)
                except Exception as e:
                    logger.debug(f"Failed to get telemetry for practice driver {driver_code}: {e}")
                    
            if not tel_features:
                tel_features = estimate_telemetry_features(None, is_2026, team_name)
                
            practice_data = {
                "position": position,
                "fastest_lap_ms": fastest_lap_ms,
                "median_lap_ms": median_lap_ms,
                "avg_lap_ms": avg_lap_ms,
                "teammate_median_lap_ms": teammate_median_lap_ms,
                "laps_run": laps_run,
                **tel_features
            }
            # Remove None values
            practice_data = {k: v for k, v in practice_data.items() if v is not None}
            upsert_free_practice(db_session_id, driver_id, practice_data)
            
    elif session_type == "Qualifying":
        logger.info("Processing qualifying session results...")
        for driver_code in session.drivers:
            drv_info = session.get_driver(driver_code)
            drv_abbr = drv_info.get("Abbreviation", driver_code)
            drv_name = drv_info["FullName"]
            team_name = drv_info["TeamName"]
            driver_id = resolve_driver_id(drv_abbr, drv_name, code_map, name_map, db_driver_ids)
            
            # Read official qualifying times and position
            position = 20
            q1_time, q2_time, q3_time = None, None, None
            
            try:
                res_row = session.results[session.results["DriverNumber"] == driver_code]
                if not res_row.empty:
                    position = int(res_row.iloc[0]["Position"])
                    # Convert pandas timedeltas to strings '0 days HH:MM:SS.ffffff' or None
                    q1_td = res_row.iloc[0]["Q1"]
                    q2_td = res_row.iloc[0]["Q2"]
                    q3_td = res_row.iloc[0]["Q3"]
                    q1_time = str(q1_td) if not pd.isna(q1_td) else None
                    q2_time = str(q2_td) if not pd.isna(q2_td) else None
                    q3_time = str(q3_td) if not pd.isna(q3_td) else None
            except Exception as e:
                logger.warning(f"Error parsing qualifying results for {driver_code}: {e}")
                
            # Telemetry features from fastest lap in qualifying
            tel_features = {}
            driver_laps = laps_df[laps_df["Driver"] == driver_code]
            accurate_laps = driver_laps[driver_laps["IsAccurate"] == True]
            if len(accurate_laps) > 0:
                try:
                    fastest_lap_obj = accurate_laps.pick_fastest()
                    tel = fastest_lap_obj.get_telemetry()
                    tel_features = estimate_telemetry_features(tel, is_2026, team_name)
                except Exception as e:
                    logger.debug(f"Failed to get telemetry for qualifying driver {driver_code}: {e}")
                    
            if not tel_features:
                tel_features = estimate_telemetry_features(None, is_2026, team_name)
                
            qualy_data = {
                "position": position,
                "q1_time": q1_time,
                "q2_time": q2_time,
                "q3_time": q3_time,
                **tel_features
            }
            qualy_data = {k: v for k, v in qualy_data.items() if v is not None}
            upsert_qualifying_result(db_session_id, driver_id, qualy_data)
            
    elif session_type in ["Race", "Sprint"]:
        logger.info(f"Processing race session {session_type} results...")
        for driver_code in session.drivers:
            drv_info = session.get_driver(driver_code)
            drv_abbr = drv_info.get("Abbreviation", driver_code)
            drv_name = drv_info["FullName"]
            team_name = drv_info["TeamName"]
            driver_id = resolve_driver_id(drv_abbr, drv_name, code_map, name_map, db_driver_ids)
            
            grid = 20
            position = 20
            points = 0.0
            status = "Finished"
            
            try:
                res_row = session.results[session.results["DriverNumber"] == driver_code]
                if not res_row.empty:
                    grid = int(res_row.iloc[0]["GridPosition"])
                    position = int(res_row.iloc[0]["Position"])
                    points = float(res_row.iloc[0]["Points"])
                    status = str(res_row.iloc[0]["Status"])
            except Exception as e:
                logger.warning(f"Error parsing race results for {driver_code}: {e}")
                
            # Telemetry features from fastest lap in race
            tel_features = {}
            driver_laps = laps_df[laps_df["Driver"] == driver_code]
            accurate_laps = driver_laps[driver_laps["IsAccurate"] == True]
            if len(accurate_laps) > 0:
                try:
                    fastest_lap_obj = accurate_laps.pick_fastest()
                    tel = fastest_lap_obj.get_telemetry()
                    tel_features = estimate_telemetry_features(tel, is_2026, team_name)
                except Exception as e:
                    logger.debug(f"Failed to get telemetry for race driver {driver_code}: {e}")
                    
            if not tel_features:
                tel_features = estimate_telemetry_features(None, is_2026, team_name)
                
            race_data = {
                "grid": grid,
                "position": position,
                "points": points,
                "status": status,
                **tel_features
            }
            race_data = {k: v for k, v in race_data.items() if v is not None}
            upsert_race_result(db_session_id, driver_id, race_data)
            
    logger.info(f"--- Completed Ingestion for session {session_type} successfully! ---")
    return True

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Ingest Formula 1 session telemetry and results.")
    parser.add_argument("--start-year", type=int, default=2026, help="Season start year (e.g. 2026)")
    parser.add_argument("--end-year", type=int, default=2026, help="Season end year (e.g. 2026)")
    parser.add_argument("--round", type=int, default=None, help="Round number (e.g. 1). If None, ingests all rounds")
    parser.add_argument("--session", type=str, default=None, choices=["FP1", "FP2", "FP3", "Qualifying", "Race", "Sprint", "Sprint Shootout"], help="Session type")
    
    args = parser.parse_args()
    
    # Loop over years and rounds
    for yr in range(args.start_year, args.end_year + 1):
        try:
            sched = fastf1.get_event_schedule(yr)
        except Exception as e:
            logger.error(f"Could not load event schedule for year {yr}: {e}")
            continue
            
        rounds = [args.round] if args.round is not None else sorted(list(sched["RoundNumber"].unique()))
        
        # Remove Round 0 (testing rounds)
        rounds = [r for r in rounds if r > 0]
        
        for r_num in rounds:
            # Check event format
            try:
                event = sched[sched["RoundNumber"] == r_num].iloc[0]
            except:
                continue
                
            fmt = event["EventFormat"]
            if fmt == "testing":
                continue
                
            # Determine available sessions for this round
            if args.session:
                sessions_to_run = [args.session]
            else:
                if fmt == "sprint_qualifying":
                    sessions_to_run = ["FP1", "Sprint Shootout", "Sprint", "Qualifying", "Race"]
                else:
                    sessions_to_run = ["FP1", "FP2", "FP3", "Qualifying", "Race"]
                    
            for s_type in sessions_to_run:
                try:
                    ingest_session(yr, r_num, s_type)
                except Exception as e:
                    logger.error(f"Failed to ingest {yr} Round {r_num} [{s_type}]: {e}")
