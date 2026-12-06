<div align="center">

# StreamGuard

### Real-Time Concept Drift Detection, Root-Cause Attribution & Adaptive ML Observability

[![CI](https://github.com/Vu-Viet-Phong/streamguard/actions/workflows/ci.yml/badge.svg)](https://github.com/Vu-Viet-Phong/streamguard/actions/workflows/ci.yml)
[![Python 3.9+](https://img.shields.io/badge/Python-3.9%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115%2B-009688?style=for-the-badge&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![Next.js 15](https://img.shields.io/badge/Next.js-15-000000?style=for-the-badge&logo=nextdotjs&logoColor=white)](https://nextjs.org/)
[![TypeScript](https://img.shields.io/badge/TypeScript-6-3178C6?style=for-the-badge&logo=typescript&logoColor=white)](https://www.typescriptlang.org/)
[![River](https://img.shields.io/badge/River-Online%20ML-0EA5E9?style=for-the-badge)](https://riverml.xyz/)
[![Docker](https://img.shields.io/badge/Docker-Compose-2496ED?style=for-the-badge&logo=docker&logoColor=white)](./docker-compose.yml)

*Evolved from a 2024 Undergraduate Pre-Thesis on Concept Drift Detection into a full-stack ML Observability & Auto-Healing Platform.*

[Quickstart](#-quickstart) · [Architecture](#-system-architecture) · [Benchmarks](#-observed-benchmarks) · [API Reference](#-api-reference) · [Deployment](#-cloud-deployment)

</div>

---

## Dashboard Showcase (`dark-purple` Smoked Liquid Glass UI)

### 1. Live Stream Replay, Champion–Challenger & Root-Cause Attribution
Stream datasets chunk-by-chunk over WebSocket while comparing a **Static Baseline**, a **Shadow-Validated Champion–Challenger Adaptive RF**, and an **Online Hoeffding Adaptive Tree**—complete with **KS-to-Error Root-Cause ranking** and **Feature Importance Shift**.

![StreamGuard Live Model Race](docs/screenshots/live-model-race.png)

### 2. Text & Embedding Drift Lab (RBF-MMD² + Cosine Shift + 2D PCA)
Detect semantic topic drift in unstructured text streams using **TF-IDF/SVD embeddings**, **RBF-kernel MMD² permutation testing**, **Cosine Centroid Distance**, and **2D PCA cluster projections**, alongside tabular **KS + ECDF $D$-max** and **$\chi^2$ / TVD** categorical drift.

![StreamGuard Embedding Drift Lab](docs/screenshots/embedding-drift-lab.png)

---

## System Architecture

```mermaid
flowchart LR
    A["Data Sources\n(ELEC2 · FinTech · IoT · Custom CSV · /api/ingest)"] --> B["Chronological Evaluation Engine\n(Classification & Regression)"]
    B --> C["Distribution Drift\nKS · JS · Wasserstein · PSI · Chi2 · MMD"]
    B --> D["Concept & Multivariate Drift\nADWIN · PCA MSE · Root-Cause r"]
    B --> E["Safe Champion-Challenger\nShadow Duel · Model Registry · Rollback"]
    C & D & E --> F["FastAPI + SQLite + Webhooks\nREST · WS /api/ws/stream · Discord/Slack"]
    F --> G["Next.js + Apache ECharts\nSmoked Liquid Glass UI"]
    F --> H["Audit Reports\nHTML & JSON Export"]
```

---

## Key Capabilities

- **Classification & Regression Streaming:** Monitor both binary classification (`Accuracy`, `F1`, `Log-Loss`, CBPE delayed-label estimate) and continuous forecasting (`RMSE`, `MAE`, `R²`).
- **Safe Champion–Challenger & Model Registry:** Instead of blindly overwriting models on drift, Challengers are shadow-evaluated on the next incoming chunk and only promoted if they beat the active Champion—persisted in SQLite with **1-click Rollback**.
- **Root-Cause & Feature Importance Shift:** Correlates each feature's KS drift trajectory with model error spikes (`Pearson r` & `Impact Score`) and tracks how model feature importances shift across regimes.
- **Multi-Modal Drift Suite:**
  - *Numeric:* Two-sample KS-test (`p < α` + ECDF $D$-max), Jensen-Shannon, Wasserstein, PSI.
  - *Categorical:* Pearson's Chi-Square ($\chi^2$) + Total Variation Distance (TVD).
  - *Multivariate:* PCA reconstruction MSE threshold monitor.
  - *Text / Embeddings:* TF-IDF/SVD embeddings + RBF-kernel **MMD²** permutation test + **Cosine Centroid Distance** + 2D PCA cluster scatter.
- **Real-Time Ingestion Gateway & Webhooks:** Ingest external JSON records via `POST /api/ingest/{dataset_id}` for micro-batch scoring & drift detection, and dispatch automated alerts to **Discord**, **Slack**, or generic JSON webhooks.
- **Automated Data Quality Auditing:** Automatically flags zero-variance / imputed blocks (such as Phase 1 `vicprice`, `vicdemand`, `transfer` in ELEC2).

---

## Observed Benchmarks

All benchmarks run chronologically (predict-then-evaluate, zero data leakage) with `safe_champion_challenger=True`:

| Dataset | Task & Drift Profile | Samples | Static Baseline | Adaptive Champion | Online HAT | Alerts / Promoted / Rejected |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **`fintech_credit`** | Classification *(Sudden + Gradual)* | 21,000 | 66.24% Acc | **87.00% Acc** (`+20.76%`) | 81.30% Acc (`+15.06%`) | 2 / 2 / 0 |
| **`elec2_regression`** | Regression *(Spot Price Forecast)* | 40,512 | 0.0420 RMSE | **0.0261 RMSE** (`-0.0159`) | 0.0297 RMSE (`-0.0123`) | 19 / 8 / 11 |
| **`iot_sensor`** | Classification *(Continuous RBF + Calibration)* | 15,600 | 62.24% Acc | 75.14% Acc | **77.77% Acc** | — |
| **`elec2`** | Classification *(Australian Electricity)* | 40,512 | 72.71% Acc | 76.57% Acc | **79.88% Acc** | — |

---

## Evolution from the 2024 Pre-Thesis

| Dimension | 2024 Pre-Thesis (`notebooks/legacy_prethesis_2024.ipynb`) | StreamGuard v2 (2026 Platform) |
| :--- | :--- | :--- |
| **KS Hypothesis Rule** | Compared `pvalue < statistic` | Corrected to `pvalue < alpha` + effect size ($D$-stat), JS, Wasserstein, PSI, $\chi^2$, MMD |
| **Drift Scope** | Univariate $p(X)$ only (4 features) | Numeric + Categorical + Multivariate PCA + Text Embeddings + ADWIN Concept Drift |
| **Model Adaptation** | Random 70/30 split, no adaptation | Chronological Champion–Challenger shadow validation + Online HAT + Rollback Registry |
| **Diagnostics** | Static density plots | Root-Cause attribution, Feature Importance shift, Automated Data Quality audit |
| **Operations** | Offline Jupyter notebook | FastAPI + WebSocket + Live `/api/ingest` + Webhook Alerts + GitHub Actions CI |

---

## Quickstart

### Option 1 — One-Command Launcher (Windows PowerShell)
```powershell
pip install -r requirements.txt
cd frontend; npm install; cd ..
.\start.ps1
```

### Option 2 — Manual Development Servers
```powershell
# Terminal 1: FastAPI Backend
python -m uvicorn backend.app.main:app --reload --host 127.0.0.1 --port 8000

# Terminal 2: Next.js Frontend
cd frontend
npm run dev
```

- Dashboard: **http://127.0.0.1:3000**
- Interactive Swagger Docs: **http://127.0.0.1:8000/docs**

### Option 3 — Docker Compose
```bash
docker compose up --build
```

### Run Tests & Build Checks
```powershell
# Backend Engine + API + WebSocket + Registry + Ingest suite (13 tests)
python -m pytest backend/tests -v

# Frontend TypeScript check & production build
cd frontend
npm run typecheck
npm run build
```

---

## Cloud Deployment

- **Backend (Render):** Blueprint ready via [render.yaml](render.yaml) using `backend/Dockerfile` with health check `/api/health`.
- **Frontend (Vercel):** Config ready via [frontend/vercel.json](frontend/vercel.json); set `NEXT_PUBLIC_API_URL` and `NEXT_PUBLIC_WS_URL` to your deployed backend URL.

---

## API Reference

| Method & Endpoint | Purpose |
| :--- | :--- |
| `GET /api/datasets` & `GET /api/datasets/{id}/eda` | List datasets and run automated EDA + Data Quality audit |
| `POST /api/datasets/inspect-csv` & `POST /api/datasets/upload` | Inspect & register custom CSV streams |
| `POST /api/analysis/feature-drift` | Numeric (KS/ECDF/KDE/JS/Wasserstein/PSI) + Categorical ($\chi^2$/TVD) + PCA MSE |
| `POST /api/analysis/race` | Execute 3-way Model Race with Champion–Challenger & Root-Cause attribution |
| `WS /api/ws/stream` | Live WebSocket stream playback (`start`, `pause`, `resume`, `speed`, `stop`) |
| `GET /api/embeddings/presets` & `POST /api/embeddings/drift` | Text/Embedding MMD² permutation test + Cosine distance + 2D PCA coordinates |
| `GET /api/models` & `POST /api/models/{id}/rollback` | List Model Registry versions and promote/rollback active Champion |
| `POST /api/ingest/{id}` & `GET /api/ingest/{id}/status` | Live external JSON record ingestion & micro-batch drift scoring |
| `GET/POST /api/alerts/configs` & `POST /api/alerts/test` | Configure Discord/Slack/Generic webhooks and view delivery logs |
| `GET /api/runs/{id}/report?format=html\|json` | Export standalone HTML or JSON Drift Audit Report |
