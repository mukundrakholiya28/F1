-- F1 MLOps System - PostgreSQL Schema Script
-- Paste this script into your Supabase SQL Editor and click 'Run' to create the database schema.

-- 1. Seasons Table
CREATE TABLE IF NOT EXISTS seasons (
    year INTEGER PRIMARY KEY,
    url TEXT
);

-- 2. Circuits Table
CREATE TABLE IF NOT EXISTS circuits (
    circuit_id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    country TEXT NOT NULL,
    track_length_km NUMERIC,
    slow_corners INTEGER,
    medium_corners INTEGER,
    fast_corners INTEGER,
    straights_count INTEGER,
    longest_straight_m NUMERIC,
    downforce_level TEXT,
    tyre_stress_level TEXT,
    traction_demand TEXT,
    braking_demand TEXT
);

-- 3. Race Weekends Table
CREATE TABLE IF NOT EXISTS race_weekends (
    race_weekend_id INTEGER PRIMARY KEY,
    year INTEGER NOT NULL REFERENCES seasons(year) ON DELETE CASCADE,
    round INTEGER NOT NULL,
    circuit_id TEXT REFERENCES circuits(circuit_id) ON DELETE SET NULL,
    name TEXT NOT NULL,
    date DATE,
    time TIME
);

-- 4. Sessions Table
CREATE TABLE IF NOT EXISTS sessions (
    session_id SERIAL PRIMARY KEY,
    race_weekend_id INTEGER NOT NULL REFERENCES race_weekends(race_weekend_id) ON DELETE CASCADE,
    session_type TEXT NOT NULL,
    avg_track_temp NUMERIC,
    avg_air_temp NUMERIC,
    rainfall INTEGER,
    UNIQUE (race_weekend_id, session_type)
);

-- 5. Drivers Table
CREATE TABLE IF NOT EXISTS drivers (
    driver_id TEXT PRIMARY KEY,
    code TEXT,
    forename TEXT,
    surname TEXT,
    nationality TEXT
);

-- 6. Free Practice Table
CREATE TABLE IF NOT EXISTS free_practice (
    session_id INTEGER REFERENCES sessions(session_id) ON DELETE CASCADE,
    driver_id TEXT REFERENCES drivers(driver_id) ON DELETE CASCADE,
    position INTEGER,
    fastest_lap_ms NUMERIC,
    median_lap_ms NUMERIC,
    avg_lap_ms NUMERIC,
    teammate_median_lap_ms NUMERIC,
    laps_run INTEGER,
    car_ice_power NUMERIC,
    car_elec_power NUMERIC,
    car_downforce NUMERIC,
    car_straight_speed NUMERIC,
    car_slow_corner_speed NUMERIC,
    car_medium_corner_speed NUMERIC,
    car_fast_corner_speed NUMERIC,
    PRIMARY KEY (session_id, driver_id)
);

-- 7. Qualifying Results Table
CREATE TABLE IF NOT EXISTS qualifying_results (
    session_id INTEGER REFERENCES sessions(session_id) ON DELETE CASCADE,
    driver_id TEXT REFERENCES drivers(driver_id) ON DELETE CASCADE,
    position INTEGER,
    q1_time TEXT,
    q2_time TEXT,
    q3_time TEXT,
    car_ice_power NUMERIC,
    car_elec_power NUMERIC,
    car_downforce NUMERIC,
    car_straight_speed NUMERIC,
    car_slow_corner_speed NUMERIC,
    car_medium_corner_speed NUMERIC,
    car_fast_corner_speed NUMERIC,
    PRIMARY KEY (session_id, driver_id)
);

-- 8. Race Results Table
CREATE TABLE IF NOT EXISTS race_results (
    session_id INTEGER REFERENCES sessions(session_id) ON DELETE CASCADE,
    driver_id TEXT REFERENCES drivers(driver_id) ON DELETE CASCADE,
    grid INTEGER,
    position INTEGER,
    points NUMERIC,
    status TEXT,
    car_ice_power NUMERIC,
    car_elec_power NUMERIC,
    car_downforce NUMERIC,
    car_straight_speed NUMERIC,
    car_slow_corner_speed NUMERIC,
    car_medium_corner_speed NUMERIC,
    car_fast_corner_speed NUMERIC,
    PRIMARY KEY (session_id, driver_id)
);
