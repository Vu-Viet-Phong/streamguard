# StreamGuard — Adaptive Data Stream & Concept Drift Monitor

**StreamGuard** is a full-stack **ML Observability, Concept Drift Detection, and Auto-Adaptation Platform** built with **FastAPI**, **River**, **Scikit-Learn**, **SciPy**, **SQLite**, **Next.js (TypeScript)**, and **Apache ECharts**.

It evolved from a 2024 Pre-Thesis research project on *Concept Drift Detection in Data Stream Mining* (`notebooks/legacy_prethesis_2024.ipynb`) into a complete end-to-end streaming workbench comparing static models against drift-triggered retraining and online learners.

---

## Key Capabilities

1. **Live Stream Replay & 3-Way Model Race (WebSocket)**
   - Streams datasets chunk-by-chunk over WebSocket (`/api/ws/stream`) with Play / Pause / Stop and variable speed (`1x`, `3x`, `10x`).
   - Evaluates three paradigms chronologically (predict-then-evaluate, zero data leakage):
     - **Static Baseline (`RandomForestClassifier`):** Trained once on the initial reference window.
     - **Adaptive Retrain (`RandomForestClassifier` + ADWIN / KS Trigger):** Detects concept & covariate drift, purges stale pre-drift chunks, and retrains cleanly on post-drift data.
     - **Online Stream Learner (`river.tree.HoeffdingAdaptiveTreeClassifier`):** Learns incrementally sample-by-sample.
   - **Delayed-Label Performance Estimation (CBPE-style):** Estimates static model accuracy from calibrated `predict_proba` confidence before ground-truth labels arrive.

2. **Statistical Deep-Dive Inspector (KS + ECDF $D$-max + Multivariate PCA)**
   - Two-sample **Kolmogorov-Smirnov test** (`p < α`) with **KDE overlay** and **ECDF curves marking the exact vertical $D$-max gap**.
   - Complementary distribution distances: **Jensen-Shannon Distance**, **Normalized Wasserstein Distance**, and **Population Stability Index (PSI)**.
   - **Multivariate Drift:** PCA reconstruction MSE shift detector (`MultivariatePCADrift`).

3. **Automated Data Quality & Benchmark Streams**
   - **`elec2` (`data/electricity-normalized.csv`):** 45,312 rows — real-world Australian Electricity Market stream. Automatically flags the Phase-1 imputed constant-value artifact in `vicprice` and `vicdemand`.
   - **`fintech_credit` (`data/fintech_credit_drift.csv`):** 24,000 rows — FinTech loan-approval stream with sudden concept drift (row 8,000), gradual drift (row 16,000), and loan-size inflation.
   - **`iot_sensor` (`data/iot_sensor_drift.csv`):** 18,000 rows — Industrial IoT telemetry stream combining continuous `RandomRBFDrift` with sudden sensor calibration shifts.
   - **Bring Your Own CSV:** Upload custom tabular/time-series CSVs directly from the dashboard.

4. **Experiment Persistence & Audit Reports**
   - Saves completed runs to SQLite (`backend/streamguard.db`, gitignored) and exports standalone **HTML** and **JSON** Drift Audit Reports (`/api/runs/{id}/report`).

---

## Observed Benchmark Results

| Dataset | Samples Evaluated | Static RF Acc | Adaptive Retrain Acc | Online HAT Acc | Drift Alerts / Retrains |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **FinTech Credit Risk** (`fintech_credit`) | 21,000 | 66.24% | **91.26%** (+25.02%) | 81.30% (+15.06%) | 3 / 3 |
| **Industrial IoT Sensors** (`iot_sensor`) | 15,600 | 62.24% | 75.14% (+12.90%) | **77.77%** (+15.53%) | 9 / 9 |
| **Australian Electricity** (`elec2`) | 40,512 | 72.71% | 76.57% (+3.86%) | **79.88%** (+7.17%) | 34 / 34 |

---

## Project Structure

```text
streamguard/
├── backend/
│   ├── app/
│   │   ├── engine/
│   │   │   ├── datasets.py      # Dataset registry, phase specs, Data Quality / EDA audit
│   │   │   ├── detectors.py     # KS-test + ECDF D-max, JS, Wasserstein, PSI, PCA drift
│   │   │   └── race.py          # Chronological 3-way Model Race & WebSocket generator
│   │   ├── db.py                # SQLite persistence via SQLAlchemy
│   │   ├── main.py              # FastAPI REST + WebSocket endpoints
│   │   ├── report.py            # Standalone HTML Audit Report renderer
│   │   └── schemas.py           # Pydantic request schemas
│   ├── tests/                   # Engine & API/WebSocket pytest suite
│   └── Dockerfile
├── frontend/
│   ├── src/
│   │   ├── app/                 # Next.js App Router layout & dashboard page
│   │   ├── components/          # LiveStreamPanel, FeatureInspectorPanel, DatasetAuditPanel, etc.
│   │   └── lib/                 # REST/WebSocket API client & TypeScript types
│   └── Dockerfile
├── data/                        # Benchmark CSV streams
├── scripts/generate_datasets.py # Reproducible FinTech & IoT stream generator
├── notebooks/                   # Legacy 2024 Pre-Thesis exploratory notebook
├── docker-compose.yml
├── requirements.txt
└── start.ps1
```

---

## Quickstart

### Option 1: Local Development (Windows PowerShell)
1. **Install dependencies:**
   ```powershell
   pip install -r requirements.txt
   cd frontend
   npm install
   cd ..
   ```
2. **Run backend tests:**
   ```powershell
   python -m pytest backend/tests -v
   ```
3. **Start both servers:**
   ```powershell
   ./start.ps1
   ```
   - Dashboard: http://127.0.0.1:3000
   - FastAPI Swagger Docs: http://127.0.0.1:8000/docs

### Option 2: Docker Compose
```bash
docker compose up --build
```
