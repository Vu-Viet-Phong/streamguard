# StreamGuard — Adaptive Data Stream & Concept Drift Monitor

Real-time **ML Observability, Concept Drift Detection, and Auto-Adaptation Platform** evolved from a 2024 Pre-Thesis research project on Concept Drift Detection in Data Stream Mining.

> **Status:** Scaffolding repository & migrating baseline dataset (`electricity-normalized.csv`).

## Planned Architecture
- **Core Engine (`backend/app/engine`):** Univariate drift (KS-test with ECDF $D$-max, Jensen-Shannon, Wasserstein, PSI), Multivariate drift (PCA reconstruction error), Real Concept Drift (`ADWIN`, `DDM`, sliding-window model metrics), Delayed-label estimation, and Static vs. Adaptive Model Race (`RandomForest`, Retraining-on-Drift, Online `ARFClassifier`).
- **Backend (`backend/`):** FastAPI + REST + WebSocket live stream playback + SQLite experiment persistence + Custom CSV upload + HTML/JSON Audit Report export.
- **Frontend (`frontend/`):** Next.js (TypeScript) + Tailwind CSS + Apache ECharts observability dashboard.
