# OpenF1 Repository Analysis Report

**OpenF1** is a free, open-source API and data pipeline that provides real-time and historical Formula 1 data. This report outlines the architecture, data structures, and F1 datasets contained in this repository.

---

## 🏗️ Repository Architecture

The codebase is written in Python (supporting Python 3.10+) and is organized into distinct services and utility modules:

```mermaid
graph TD
    F1_Feed["F1 Live Timing Feed / Scraped Sources"] --> Ingestor["Ingestor & Scraping Services"]
    Ingestor --> MongoDB[("MongoDB Database")]
    MongoDB --> FastAPI["FastAPI Query API"]
    FastAPI --> Client["Developer / Analyst Clients"]
```

### 1. Ingestor Service (`src/openf1/services/ingestor_livetiming`)
Processes and stores raw Formula 1 timing feed data.
* **Topics & Messages**: Streams raw data from F1 topics (e.g. `CarData.z`, `Position.z`, `TimingData`, `SessionInfo`).
* **Reference Time (t0)**: Uses a baseline session timestamp `t0` to convert relative timing offset metrics to absolute UTC datetimes.
* **Processing Collections**: Processes raw websocket/MQTT messages, instantiates `Document` data classes, and saves them to corresponding MongoDB collections.
* Supports **real-time ingestion** during active sessions and **historical ingestion** afterwards.

### 2. Scraping Service (`src/openf1/services/f1_scraping`)
Used for fetching and importing scheduled metadata and official standings.
* **Schedules & Sessions**: Ingests race calendars, weekend schedules, and session durations.
* **Standings & Results**: Ingests final session classifications, starting grids, and championship configurations.

### 3. Query API (`src/openf1/services/query_api`)
Exposes the database to clean JSON/CSV endpoints.
* **Technology Stack**: FastAPI, Uvicorn, MongoDB, and SlowAPI (for rate-limiting).
* **Dynamic Collection Queries**: Dynamically maps paths like `/v1/{collection}` directly to the corresponding MongoDB collections, meaning any collection defined in the database is automatically exposed as an endpoint.
* **Query Filtering**: Parses standard query parameters (supporting operators like `>=`, `<=`, `>`, `<`, `!=`) into MongoDB filters.
* **Caching**: Implements query caching for high-performance retrieval.

---

## 📊 F1 Data & Collections

OpenF1 contains highly granular F1 datasets. Below is a comprehensive list of all collections (datasets) managed by the repository:

### 1. Telemetry & Position Data
| Collection Name | Sampling Rate | Key Attributes | Description |
| :--- | :--- | :--- | :--- |
| `car_data` | ~3.7 Hz | `rpm`, `speed`, `n_gear`, `throttle`, `brake`, `drs`, `driver_number` | Real-time car telemetry detailing driver actions on track. |
| `location` | ~3.7 Hz | `x`, `y`, `z`, `driver_number` | 3D Cartesian coordinates representing approximate car track position. |

### 2. Timing & Strategy Data
| Collection Name | Key Attributes | Description |
| :--- | :--- | :--- |
| `laps` | `lap_duration`, `duration_sector_1/2/3`, `i1/i2/st_speed`, `segments_sector_1/2/3` | Granular lap timings, sector durations, speed traps (ST), and sector mini-segments. |
| `stints` | `stint_number`, `compound`, `lap_start`, `lap_end`, `tyre_age_at_start` | Tyre compound stints detailing driver strategy (e.g., Soft, Medium, Hard). |
| `pit` | `lap_number`, `lane_duration`, `stop_duration` | Pit lane durations and stationary stop durations (stop durations from late 2024 US GP onwards). |
| `intervals` | `gap_to_leader`, `interval` | Real-time gaps between drivers and the leader during races (updated every ~4 seconds). |

### 3. Events & Standings
| Collection Name | Key Attributes | Description |
| :--- | :--- | :--- |
| `overtakes` | `overtaking_driver_number`, `overtaken_driver_number`, `position` | Historical overtakes recorded during races, including on-track and pit strategy overtakes. |
| `position` | `position`, `driver_number` | Live position rankings of all drivers throughout a session. |
| `race_control` | `category`, `flag`, `message`, `scope` | Official race control messages (e.g., Yellow Flag, Safety Car, DRS enabled). |
| `championship_drivers` | `points_current`, `points_start`, `position_current`, `position_start` | Live standings points and ranks for drivers (only for race sessions). |
| `championship_teams` | `points_current`, `points_start`, `position_current`, `position_start` | Live standings points and ranks for teams (only for race sessions). |

### 4. General Info & Environment
| Collection Name | Key Attributes | Description |
| :--- | :--- | :--- |
| `meetings` | `meeting_name`, `circuit_short_name`, `location`, `country_name`, `year` | Gran Grand Prix or testing weekend schedules, flags, and circuit references. |
| `sessions` | `session_name`, `session_type`, `date_start`, `date_end` | Information about practice, qualifying, sprints, and races. |
| `drivers` | `full_name`, `name_acronym`, `team_name`, `team_colour`, `headshot_url` | Complete roster profiles, telemetry colors, and official driver assets. |
| `team_radio` | `recording_url` | URLs to MP3 recordings of driver-engineer radio transmissions. |
| `weather` | `air_temperature`, `track_temperature`, `humidity`, `wind_speed`, `rainfall` | Ambient track weather conditions updated minute-by-minute. |

---

## 🛠️ Developer Integration

The repository allows users to access F1 data through several API client examples (Python, JavaScript, R, etc.), returning data in either **JSON** or **CSV** formats.

### Example: Fetching Lap Data
```bash
curl "https://api.openf1.org/v1/laps?session_key=9161&driver_number=63&lap_number=8"
```

### Example: Checking Live Telemetry Above a Certain Speed
```python
import json
from urllib.request import urlopen

response = urlopen('https://api.openf1.org/v1/car_data?driver_number=55&session_key=9159&speed>=315')
data = json.loads(response.read().decode('utf-8'))
print(data)
```

---

> [!NOTE]
> All collections map directly to API endpoints. For example, querying `/v1/weather` searches the `weather` MongoDB collection, and `/v1/car_data` searches `car_data`.
