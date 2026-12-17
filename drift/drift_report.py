
from pathlib import Path

import numpy as np
import pandas as pd
from evidently import Report
from evidently.presets import DataDriftPreset


FEATURES = [
    "tenure_months",
    "monthly_charges",
    "contract",
    "internet_service",
    "support_calls",
]


def shifted_requests(ref: pd.DataFrame, n: int = 500, seed: int = 7):
    rng = np.random.default_rng(seed)

    cur = ref.sample(
        n,
        replace=True,
        random_state=seed
    ).reset_index(drop=True)

    # Simulate newer customers
    cur["tenure_months"] = (
        cur["tenure_months"] * 0.4
    ).round().astype(int)

    # Simulate higher monthly charges
    cur["monthly_charges"] = (
        cur["monthly_charges"] * 1.25
        + rng.normal(0, 5, n)
    ).round(2)

    # Simulate fewer long-term contracts
    cur.loc[
        rng.random(n) < 0.3,
        "contract"
    ] = "month-to-month"

    return cur


# Load reference data
ref = pd.read_csv("churn_v1.csv")[FEATURES]

# Generate shifted data
current = shifted_requests(ref)

# Run drift detection
report = Report([DataDriftPreset()])
snapshot = report.run(
    reference_data=ref,
    current_data=current
)

# Save HTML report
Path("reports").mkdir(exist_ok=True)
snapshot.save_html("reports/drift_report.html")

print("Drift report saved successfully!")
