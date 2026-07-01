# F1 Race Winner Prediction System - Architectural Walkthrough

This document outlines the end-to-end MLOps pipeline, detailing the path from raw signal collection to physics-based telemetry modeling, feature aggregation, dual-stage modeling, and continuous retraining.

---

### 📊 Flowchart Schema (Text Representation)

```text
┌────────────────────────────────────────────────────────┐
│                   1. DATA COLLECTION                   │
│  ┌───────────────────────┐   ┌──────────────────────┐  │
│  │ FastF1 / Timing Sheets │   │  OpenWeather / Temp  │  │
│  └───────────┬───────────┘   └──────────┬───────────┘  │
│              │                          │              │
│              ▼                          ▼              │
│         ┌────────────────────────────────────┐         │
│         │     Ingestion Script (ingest.py)   │         │
│         └─────────────────┬──────────────────┘         │
└───────────────────────────┼────────────────────────────┘
                            │
                            ▼
┌────────────────────────────────────────────────────────┐
│            2. PHYSICS & FEATURE ENGINEERING            │
│         ┌────────────────────────────────────┐         │
│         │     Filter Laps (Deleted == False) │         │
│         └─────────────────┬──────────────────┘         │
│                           ▼                            │
│         ┌────────────────────────────────────┐         │
│         │     Physics Telemetry Estimator    │         │
│         │  - Curvature & Lateral G           │         │
│         │  - ICE Power vs ERS Split          │         │
│         └─────────────────┬──────────────────┘         │
│                           ▼                            │
│                  ┌──────────────────┐                  │
│                  │   Supabase DB    │                  │
│                  └────────┬─────────┘                  │
│                           ▼                            │
│         ┌────────────────────────────────────┐         │
│         │  Feature Pipeline (extract_feats)  │         │
│         │  - Teammate Pace Deltas            │         │
│         │  - Grip Evolution & Wet Affinities │         │
│         └─────────────────┬──────────────────┘         │
└───────────────────────────┼────────────────────────────┘
                            │
                            ▼
┌────────────────────────────────────────────────────────┐
│            3. DUAL-STAGE MODEL ARCHITECTURE            │
│         ┌────────────────────────────────────┐         │
│         │   Model 1 (Qualifying Predictor)   │         │
│         │          - XGBRegressor -          │         │
│         └─────────────────┬──────────────────┘         │
│                           ▼                            │
│                  ┌──────────────────┐                  │
│                  │  Predicted Grid  │                  │
│                  └────────┬─────────┘                  │
│                           ▼                            │
│         ┌────────────────────────────────────┐         │
│         │      Model 2 (Race Predictor)      │         │
│         │            - XGBRanker -           │         │
│         └─────────────────┬──────────────────┘         │
└───────────────────────────┼────────────────────────────┘
                            │
                            ▼
┌────────────────────────────────────────────────────────┐
│         4. CONTINUOUS RETRAINING & MLOPS LOOP          │
│         ┌────────────────────────────────────┐         │
│         │   MLOps Orchestrator checks for    │         │
│         │   completed races in calendar      │         │
│         └─────────────────┬──────────────────┘         │
│                           ▼                            │
│         ┌────────────────────────────────────┐         │
│         │    Automated Ingestion of Results  │         │
│         └─────────────────┬──────────────────┘         │
│                           ▼                            │
│         ┌────────────────────────────────────┐         │
│         │   Re-run Features & Retrain Models │         │
│         └────────────────────────────────────┘         │
└────────────────────────────────────────────────────────┘
```

---

## 🛠️ Step-by-Step Pipeline Phases

### Phase 1: Data Collection & Cleaning
The system gathers raw telemetry, timing records, and coordinates from two main APIs:
1. **Timing Sheets & Granular Laps**: Downloaded via `fastf1` (session statuses, telemetry sweeps, compound history, lap times).
2. **Environmental Conditions**: Retrieved via `OpenWeather` Map based on fixed circuit coordinates. If coordinates or the weather service fails, the pipeline falls back to FastF1's minute-by-minute track weather feed.
3. **Data Cleaning**:
   - **Track Limit Violations**: FastF1 tags deleted lap times (e.g., crossing white lines). The ingestor automatically cleans them out by filtering `Lap.Deleted == False` to ensure training and telemetry profiles are not skewed by illegal driver lines.
   - **Timing Anomalies**: Drops out-laps, pit entries, and incomplete timings using `Lap.IsAccurate == True`.

---

### Phase 2: Physics Telemetry Feature Engineering
Because official F1 engine maps and aerodynamic profiles are proprietary, the ingestor solves the inverse vehicle dynamics problem using standard physics equations on high-frequency telemetry channels (`Speed`, `Throttle`, `Brake`, `RPM`, `X`, `Y` coordinates):

1. **Aerodynamic Downforce (Lateral G Indicator)**:
   Computes trajectory curvature $K$ from the 2D path coordinates $X(t)$ and $Y(t)$:
   $$K = \frac{|x' y'' - y' x''|}{(x'^2 + y'^2)^{1.5}}$$
   Calculates lateral G acceleration: $a_{lat} = v^2 \cdot K$. The downforce profile is derived from peak G-force loads pulled through high-speed cornering sections ($v \ge 180$ km/h).

2. **ICE vs. Battery (ERS) Power Estimation**:
   Computes total tractive effort $P_{total}$ required during acceleration:
   $$P_{total} = (m \cdot a_{long} + 0.5 \cdot \rho \cdot C_d \cdot A \cdot v^2 + f_{rr} \cdot m \cdot g) \cdot v$$
   Where $m=800$ kg, $C_d A=1.5$ (F1 drag profile), and $f_{rr}=0.015$. The system separates MGU-K battery deployment (up to $470$ HP for 2026 ERS regulations, or $160$ HP for pre-2026 regulations) from the ICE power, estimating pure mechanical power output. (For the 2026 season, these are mapped to constructor limits to ensure exact database rating indexes).

---

### Phase 3: Dataset Feature Engineering
The pipeline joins the raw tables and maps driver entries chronologically without data leakage:
- **Practice Pace Aggregation**: Reconstructs the weekend's practice statistics by calculating best lap times, mean paces, and total run lengths across FP1, FP2, and FP3.
- **Teammate Pacings**: Computes teammate pace deltas during practices: `median_lap_ms - teammate_median_lap_ms`.
- **Track Evolution**: Computes grip improvements as the percentage change in the session average lap times from FP1 to FP3.
- **Chronological Affinity**: Deduces driver affinity at a specific circuit and wet-weather capability using only race sessions prior to the current race date.
- **Grid Penalties**: Deduces grid penalties during validation by calculating the offset between the actual starting grid and the official qualifying results.

---

### Phase 4: Model Training (Dual-Stage Pipeline)
1. **Model 1 (Qualifying Predictor)**:
   - **Algorithm**: `XGBRegressor`.
   - **Process**: Regresses practice pace, weather predictions, and track evolution to predict qualifying lap times. Raw output predictions are ranked ascendingly per session, yielding unique grid slots (1–20).
2. **Model 2 (Race Predictor)**:
   - **Algorithm**: Learning-to-Rank `XGBRanker` optimizing NDCG.
   - **Process**: Takes qualifying grid slots (either simulated from Model 1 or actuals), teammate qualifying time deltas, and driver affinities. Standings are mapped to target relevance scores: `score = 23 - position`.

---

### Phase 5: Continuous MLOps Upgrade & Self-Retraining
The orchestrator maintains the system's continuous accuracy loop:

1. **Schedule Monitoring**: Periodically compares the current UTC time against the FastF1 event schedule.
2. **Automated Ingestion**: Immediately after a session's end window closes, the orchestrator triggers ingestion for missing sessions.
3. **Automatic Retraining Trigger**:
   - If the newly ingested session is **Qualifying** or **Race**, the orchestrator auto-triggers the feature engineering script to extract fresh data.
   - The orchestrator then calls the training scripts, retraining Model 1 and Model 2 on all historical data plus the newly completed session.
   - This ensures the model weights continuously adapt to changing car upgrades and driver forms.
4. **Upgraded Predictions**: The system automatically executes predictions for the upcoming race using the freshly updated model parameters.

---

## 🏁 How to Run the Pipeline

Here is the sequential command flow to run each phase of the project manually:

```bash
# 1. Ingest Data for Barcelona (Round 7, 2026)
python main.py ingest --start-year 2026 --end-year 2026 --round 7 --session Race

# 2. Extract features into CSV datasets
python main.py extract-features

# 3. Train Model 1 (Qualifying Predictor)
python main.py train-qualy

# 4. Train Model 2 (Race Standings Ranker)
python main.py train-race

# 5. Run predictions for the weekend (using actual grid by default)
python main.py predict --year 2026 --round 7

# 6. Execute the automated calendar daemon scan
python main.py orchestrate --year 2026
```
