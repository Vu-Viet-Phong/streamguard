"""Generate reproducible Data Science benchmark streams with known drift regimes."""
from pathlib import Path
import numpy as np
import pandas as pd
from river.datasets import synth


DATA_DIR = Path(__file__).resolve().parent.parent / "data"


def build_fintech_credit_stream(n_rows: int = 24000, seed: int = 42) -> pd.DataFrame:
    """Create a 3-regime FinTech loan-approval stream with sudden and gradual concept drift.

    Features mirror the classic Agrawal loan risk domain:
    salary, commission, age, elevel, car, zipcode, hvalue, hyears, loan -> target (approved).
    """
    # Regime 1 (0..8000): Agrawal classification_function=0 (age/salary rules)
    # Regime 2 (8000..16000): Sudden drift -> classification_function=2
    # Regime 3 (16000..24000): Gradual drift -> classification_function=4
    s1 = iter(synth.Agrawal(classification_function=0, seed=seed, balance_classes=True, perturbation=0.05))
    s2 = iter(synth.Agrawal(classification_function=2, seed=seed + 1, balance_classes=True, perturbation=0.05))
    s3 = iter(synth.Agrawal(classification_function=4, seed=seed + 2, balance_classes=True, perturbation=0.05))

    rng = np.random.default_rng(seed)
    rows = []
    for idx in range(n_rows):
        if idx < 8000:
            x, y = next(s1)
        elif idx < 15000:
            x, y = next(s2)
        elif idx < 17000:
            # Gradual sigmoid transition from regime 2 to regime 3 around idx=16000
            p_r3 = 1.0 / (1.0 + np.exp(-0.004 * (idx - 16000)))
            x, y = next(s3) if rng.random() < p_r3 else next(s2)
        else:
            x, y = next(s3)

        # Also inject realistic covariate shift in Regime 3 (inflation / higher loan requests)
        loan_mult = 1.0 if idx < 16000 else 1.0 + 0.35 * min(1.0, (idx - 16000) / 4000.0)
        salary_shift = 0.0 if idx < 12000 else 12000.0 * min(1.0, (idx - 12000) / 6000.0)
        rows.append(
            {
                "step": idx,
                "salary": round(float(x["salary"]) + salary_shift, 2),
                "commission": round(float(x["commission"]), 2),
                "age": int(x["age"]),
                "elevel": int(x["elevel"]),
                "hvalue": round(float(x["hvalue"]), 2),
                "hyears": int(x["hyears"]),
                "loan": round(float(x["loan"]) * loan_mult + rng.normal(0, 500), 2),
                "approved": int(y),
            }
        )
    return pd.DataFrame(rows)


def build_iot_sensor_stream(n_rows: int = 18000, seed: int = 101) -> pd.DataFrame:
    """Create an Industrial IoT predictive-maintenance stream with continuous + sudden sensor drift."""
    stream = synth.RandomRBFDrift(
        seed_model=seed,
        seed_sample=seed + 10,
        n_classes=2,
        n_features=6,
        n_centroids=12,
        change_speed=0.0012,
        n_drift_centroids=6,
    )
    rng = np.random.default_rng(seed)
    rows = []
    for idx, (x, y) in enumerate(stream.take(n_rows)):
        # Inject sudden calibration shift on vibration & temperature after step 9000
        vib_offset = 0.35 if idx >= 9000 else 0.0
        temp_scale = 1.25 if idx >= 12000 else 1.0
        rows.append(
            {
                "step": idx,
                "vibration": round(float(x[0]) + vib_offset + rng.normal(0, 0.02), 5),
                "temperature": round(float(x[1]) * temp_scale + rng.normal(0, 0.02), 5),
                "pressure": round(float(x[2]), 5),
                "rpm_norm": round(float(x[3]), 5),
                "voltage": round(float(x[4]), 5),
                "acoustic_db": round(float(x[5]), 5),
                "fault": int(y),
            }
        )
    return pd.DataFrame(rows)


def main() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    fintech_df = build_fintech_credit_stream()
    fintech_path = DATA_DIR / "fintech_credit_drift.csv"
    fintech_df.to_csv(fintech_path, index=False)
    print(f"Saved {fintech_path} ({len(fintech_df)} rows, target rate={fintech_df['approved'].mean():.3f})")

    iot_df = build_iot_sensor_stream()
    iot_path = DATA_DIR / "iot_sensor_drift.csv"
    iot_df.to_csv(iot_path, index=False)
    print(f"Saved {iot_path} ({len(iot_df)} rows, target rate={iot_df['fault'].mean():.3f})")


if __name__ == "__main__":
    main()
