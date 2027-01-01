import json
from pathlib import Path

import numpy as np
import pandas as pd


# --------------------------------------------------
# 1. Project paths
# --------------------------------------------------

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"

SESSION_ID = "20261209_151546_109193"


# --------------------------------------------------
# 2. Load classified synchronized events
# --------------------------------------------------

events_path = (
    RESULTS /
    f"classified_sync_events_{SESSION_ID}.csv"
)

if not events_path.exists():
    raise FileNotFoundError(events_path)

events = pd.read_csv(events_path)

print("Classified eye events loaded successfully!")


# --------------------------------------------------
# 3. Verify required columns
# --------------------------------------------------

required_columns = [
    "event_id",
    "event_type",
    "blink_duration"
]

for column in required_columns:

    if column not in events.columns:
        raise ValueError(
            f"Missing required column: {column}"
        )

if events["event_id"].duplicated().any():
    raise ValueError("Duplicate event IDs detected.")


# --------------------------------------------------
# 4. Select blink candidates only
# --------------------------------------------------

blinks = events[
    events["event_type"] == "BLINK_CANDIDATE"
].copy()

durations = pd.to_numeric(
    blinks["blink_duration"],
    errors="coerce"
).to_numpy(dtype=float)

if not np.isfinite(durations).all():
    raise ValueError("Invalid blink durations.")

if np.any(durations <= 0):
    raise ValueError("Non-positive blink durations.")

blink_count = len(durations)

if blink_count < 2:
    raise ValueError(
        "At least two blink candidates are required."
    )


# --------------------------------------------------
# 5. Calculate blink variability
# --------------------------------------------------

mean_duration = float(np.mean(durations))

median_duration = float(np.median(durations))

blink_variability = float(
    np.std(durations, ddof=0)
)

variance = float(
    np.var(durations, ddof=0)
)

minimum_duration = float(np.min(durations))

maximum_duration = float(np.max(durations))

duration_range = (
    maximum_duration - minimum_duration
)

coefficient_of_variation = (
    blink_variability / mean_duration
) * 100


# --------------------------------------------------
# 6. Display results
# --------------------------------------------------

print("\n--- Blink Variability Summary ---")

print(f"Session ID: {SESSION_ID}")

print(f"Total classified events: {len(events)}")

print(f"Blink candidates: {blink_count}")

print(
    f"Excluded closure events: "
    f"{len(events) - blink_count}"
)

print(
    f"\nMean blink duration: "
    f"{mean_duration:.4f}s"
)

print(
    f"Median blink duration: "
    f"{median_duration:.4f}s"
)

print(
    f"Minimum blink duration: "
    f"{minimum_duration:.4f}s"
)

print(
    f"Maximum blink duration: "
    f"{maximum_duration:.4f}s"
)

print(
    f"Blink duration range: "
    f"{duration_range:.4f}s"
)

print(
    f"\nBlink variability (SD): "
    f"{blink_variability:.4f}s"
)

print(
    f"Blink variability in milliseconds: "
    f"{blink_variability * 1000:.2f} ms"
)

print(
    f"Variance: {variance:.6f} s^2"
)

print(
    f"Coefficient of variation: "
    f"{coefficient_of_variation:.2f}%"
)


# --------------------------------------------------
# 7. Save results
# --------------------------------------------------

summary = {
    "session_id": SESSION_ID,
    "source_file": events_path.name,
    "blink_count": blink_count,
    "excluded_events": len(events) - blink_count,
    "mean_blink_duration_seconds": mean_duration,
    "median_blink_duration_seconds": median_duration,
    "minimum_blink_duration_seconds": minimum_duration,
    "maximum_blink_duration_seconds": maximum_duration,
    "blink_duration_range_seconds": duration_range,
    "blink_variability_seconds": blink_variability,
    "blink_variability_ms": blink_variability * 1000,
    "variance_seconds_squared": variance,
    "coefficient_of_variation_percent":
        coefficient_of_variation,
    "measurement_method":
        "Population standard deviation of blink duration"
}

summary_path = (
    RESULTS /
    f"blink_variability_{SESSION_ID}.json"
)

with open(
    summary_path,
    "w",
    encoding="utf-8"
) as file:

    json.dump(summary, file, indent=4)

print("\nResults saved successfully!")
print(summary_path)

print("\nBlink variability calculation completed!")

#python src/21_blink_variability.py