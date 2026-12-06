<div align="center">

# StreamGuard

### Real-Time Concept Drift Detection, ML Observability & Adaptive Stream Healing

[![Python 3.9+](https://img.shields.io/badge/Python-3.9%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115%2B-009688?style=for-the-badge&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![Next.js 15](https://img.shields.io/badge/Next.js-15-000000?style=for-the-badge&logo=nextdotjs&logoColor=white)](https://nextjs.org/)
[![TypeScript](https://img.shields.io/badge/TypeScript-6-3178C6?style=for-the-badge&logo=typescript&logoColor=white)](https://www.typescriptlang.org/)
[![River](https://img.shields.io/badge/River-Online%20ML-0EA5E9?style=for-the-badge)](https://riverml.xyz/)
[![Docker](https://img.shields.io/badge/Docker-Compose-2496ED?style=for-the-badge&logo=docker&logoColor=white)](./docker-compose.yml)

*Evolved from a 2024 Undergraduate Pre-Thesis on Concept Drift Detection into a full-stack streaming ML observability workbench.*

[Quickstart](#-quickstart) · [Architecture](#-system-architecture) · [Benchmarks](#-observed-benchmarks) · [API Reference](#-api-reference)

</div>

---

## Dashboard Showcase (`dark-purple` Smoked Liquid Glass UI)

### 1. Live Stream Replay & 3-Way Model Race
Watch a static baseline model degrade under sudden & gradual drift while **ADWIN/KS-triggered retraining** and an **Online Hoeffding Adaptive Tree** automatically recover in real time over WebSocket.

![StreamGuard Live Model Race](docs/screenshots/live-model-race.png)

### 2. Statistical Deep-Dive (KS + Exact ECDF $D$-max + Multivariate PCA)
Compare any two chronological regimes with **KDE probability density overlays**, **ECDF curves marking the exact vertical $D$-max separation**, and a full multi-metric univariate drift matrix (**KS**, **Jensen-Shannon**, **Wasserstein**, **PSI**).

![StreamGuard Statistical Deep-Dive](docs/screenshots/statistical-deep-dive.png)

---

## System Architecture

```mermaid
flowchart LR
    A["Streaming Datasets\n(ELEC2 · FinTech · IoT · Custom CSV)"] --> B["Chronological Chunk Engine\n(Zero Data Leakage)"]
    B --> C["Univariate Drift\nKS (p < α) · JS · Wasserstein · PSI"]
    B --> D["Multivariate & Concept Drift\nPCA Reconstruction MSE · ADWIN"]
    B --> E["3-Way Model Race\nStatic RF · Adaptive RF · Online HAT"]
    C & D & E --> F["FastAPI Backend\nREST API · WebSocket /ws/stream · SQLite"]
    F --> G["Next.js + Apache ECharts\nSmoked Liquid Glass Dashboard"]
    F --> H["Audit Reports\nStandalone HTML & JSON Export"]
```

---

## Key Capabilities

- **True Chronological Stream Evaluation:** Evaluates models strictly *predict-then-evaluate* chunk-by-chunk—no random shuffling across future timestamps.
- **3-Paradigm Adaptive Model Race:**
  - **Static Baseline (`RandomForestClassifier`):** Trained once on the initial reference window.
  - **Adaptive Retrain (`RandomForestClassifier` + ADWIN / KS Trigger):** Purges stale pre-drift chunks when drift fires and retrains cleanly on post-drift data.
  - **Online Stream Learner (`river.tree.HoeffdingAdaptiveTreeClassifier`):** Learns incrementally sample-by-sample.
- **Delayed-Label Confidence Estimation (CBPE-style):** Tracks expected accuracy of the static model from calibrated `predict_proba` confidence before ground-truth labels arrive.
- **Automated Data Quality Auditing:** Detects zero-variance / imputed constant blocks (such as Phase 1 `vicprice` / `vicdemand` / `transfer` in ELEC2) so data-pipeline artifacts aren't confused with organic market drift.
- **Bring Your Own CSV:** Upload any tabular/time-series CSV via the UI, map target/feature/order columns automatically, and run full drift audits & Model Races.
- **Persistence & Export:** Saves every completed stream run to SQLite (`backend/streamguard.db`) with 1-click **HTML** and **JSON** Drift Audit Report exports.

---

## Observed Benchmarks

All benchmarks were executed chronologically on the built-in streams (`backend/app/engine/race.py`):

| Dataset | Domain & Drift Profile | Samples Evaluated | Static RF | Adaptive Retrain RF | Online HAT | Drift Alerts / Retrains |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **`fintech_credit`** | FinTech Loan Approval *(Sudden + Gradual + Covariate)* | 21,000 | 66.24% | **91.26%** (`+25.02%`) | 81.30% (`+15.06%`) | 3 / 3 |
| **`iot_sensor`** | Industrial IoT Sensors *(Continuous RBF + Calibration)* | 15,600 | 62.24% | 75.14% (`+12.90%`) | **77.77%** (`+15.53%`) | 9 / 9 |
| **`elec2`** | Australian Electricity Market *(Real-World 1996–1998)* | 40,512 | 72.71% | 76.57% (`+3.86%`) | **79.88%** (`+7.17%`) | 34 / 34 |

> **Key Insight:** Drift-triggered batch retraining excels on abrupt **regime shifts** (`fintech_credit`: **91.26%**), whereas continuous sample-by-sample online learning (`HoeffdingAdaptiveTree`) leads on **gradual, non-stationary streams** (`iot_sensor` & `elec2`).

---

## Evolution from the 2024 Pre-Thesis

| Dimension | 2024 Pre-Thesis (`notebooks/legacy_prethesis_2024.ipynb`) | StreamGuard (2026 Full-Stack Platform) |
| :--- | :--- | :--- |
| **KS Hypothesis Rule** | Compared `pvalue < statistic` | Corrected to `pvalue < alpha` + effect size ($D$-stat), JS, Wasserstein, PSI |
| **Drift Scope** | Univariate $p(X)$ only (4 features) | Univariate $p(X)$ + Multivariate PCA MSE + Real Concept Drift $p(y\|X)$ via ADWIN |
| **Model Evaluation** | Random 70/30 split, disconnected from drift | Chronological prequential stream across 3 competing models |
| **Data Quality** | Phase-1 constant `vicprice`/`vicdemand` unflagged | Automated zero-variance & imputed-block detection per phase |
| **Delivery** | Static notebook & PDF report | FastAPI + WebSocket live playback + SQLite + Next.js ECharts dashboard |

---

## Quickstart

### Option 1 — One-Command Launcher (Windows PowerShell)
```powershell
# 1. Install dependencies
pip install -r requirements.txt
cd frontend; npm install; cd ..

# 2. Launch both FastAPI (:8000) & Next.js (:3000)
.\start.ps1
```

### Option 2 — Manual Development Servers
```powershell
# Terminal 1: Backend API
python -m uvicorn backend.app.main:app --reload --host 127.0.0.1 --port 8000

# Terminal 2: Frontend Dashboard
cd frontend
npm run dev
```

Open **http://127.0.0.1:3000** for the dashboard or **http://127.0.0.1:8000/docs** for interactive Swagger API docs.

### Option 3 — Docker Compose
```bash
docker compose up --build
```

### Run Automated Tests
```powershell
# Backend unit + API + WebSocket integration suite (8 tests)
python -m pytest backend/tests -v

# Frontend TypeScript check & production build
cd frontend
npm run typecheck
npm run build
```

---

## API Reference

| Method & Endpoint | Purpose |
| :--- | :--- |
| `GET /api/health` | Service health check |
| `GET /api/datasets` | List built-in and uploaded custom datasets with phase definitions |
| `GET /api/datasets/{id}/eda` | Full EDA summary, target rate timeline, and automated Data Quality warnings |
| `POST /api/datasets/inspect-csv` | Inspect uploaded CSV columns and sample values for mapping |
| `POST /api/datasets/upload` | Register a custom CSV stream |
| `POST /api/analysis/feature-drift` | Compute KS + ECDF $D$-max + KDE + JS + Wasserstein + PSI + PCA between phases |
| `POST /api/analysis/race` | Execute full chronological 3-way Model Race and persist run to SQLite |
| `WS /api/ws/stream` | Interactive WebSocket live stream (`start`, `pause`, `resume`, `speed`, `stop`) |
| `GET /api/runs` / `GET /api/runs/{id}` | List or inspect persisted experiment runs |
| `GET /api/runs/{id}/report?format=html\|json` | Export standalone HTML or JSON Drift Audit Report |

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
│   │   ├── app/                 # Next.js App Router layout, dark-purple theme & page
│   │   ├── components/          # LiveStreamPanel, FeatureInspectorPanel, DatasetAuditPanel, etc.
│   │   └── lib/                 # REST/WebSocket API client & TypeScript types
│   └── Dockerfile
├── data/                        # ELEC2, FinTech Credit Risk, and Industrial IoT streams
├── docs/screenshots/            # Dashboard showcase screenshots
├── scripts/generate_datasets.py # Reproducible FinTech & IoT stream generator
├── notebooks/                   # Archived 2024 Pre-Thesis notebook
├── docker-compose.yml
├── requirements.txt
└── start.ps1
```
