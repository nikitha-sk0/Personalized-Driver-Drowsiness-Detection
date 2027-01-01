import json
from pathlib import Path

import numpy as np
import pandas as pd


# --------------------------------------------------
# 1. Project paths
# --------------------------------------------------

ROOT = Path(__file__).resolve().parent.parent

LOGS = ROOT / "logs"
RESULTS = ROOT / "results"

SESSION_ID = "20261209_151546_109193"

MAX_FRAME_GAP = 0.2


# --------------------------------------------------
# 2. Load synchronized frame data
# --------------------------------------------------

frame_path = (
    LOGS /
    f"synchronized_frames_{SESSION_ID}.csv"
)

if not frame_path.exists():
    raise FileNotFoundError(frame_path)

frames = pd.read_csv(frame_path)

print("Synchronized frame data loaded successfully!")


# --------------------------------------------------
# 3. Validate required columns
# --------------------------------------------------

required_columns = [
    "timestamp_seconds",
    "valid_measurement",
    "current_state",
    "average_ear"
]

for column in required_columns:

    if column not in frames.columns:
        raise ValueError(
            f"Missing required column: {column}"
        )

if len(frames) < 2:
    raise ValueError("Insufficient frame data.")


# --------------------------------------------------
# 4. Prepare frame measurements
# --------------------------------------------------

timestamps = pd.to_numeric(
    frames["timestamp_seconds"],
    errors="coerce"
).to_numpy(dtype=float)

valid_flags = pd.to_numeric(
    frames["valid_measurement"],
    errors="coerce"
).fillna(0).to_numpy() == 1

ear_values = pd.to_numeric(
    frames["average_ear"],
    errors="coerce"
).to_numpy(dtype=float)

states = (
    frames["current_state"]
    .astype(str)
    .str.strip()
    .str.upper()
    .to_numpy()
)

if not np.isfinite(timestamps).all():
    raise ValueError("Invalid timestamps.")

if np.any(np.diff(timestamps) <= 0):
    raise ValueError(
        "Timestamps must be strictly increasing."
    )

known_states = {
    "OPEN",
    "CLOSING",
    "CLOSED",
    "REOPENING"
}


# --------------------------------------------------
# 5. Initialize time measurements
# --------------------------------------------------

valid_time = 0.0

closed_time = 0.0

non_closed_time = 0.0

excluded_time = 0.0

large_gap_count = 0

valid_intervals = 0

excluded_intervals = 0


# --------------------------------------------------
# 6. Calculate time between consecutive frames
# --------------------------------------------------

for i in range(len(frames) - 1):

    dt = timestamps[i + 1] - timestamps[i]

    if dt > MAX_FRAME_GAP:

        large_gap_count += 1
        excluded_intervals += 1
        excluded_time += dt

        continue

    if (
        not valid_flags[i]
        or not valid_flags[i + 1]
        or not np.isfinite(ear_values[i])
        or not np.isfinite(ear_values[i + 1])
        or states[i] not in known_states
        or states[i + 1] not in known_states
    ):

        excluded_intervals += 1
        excluded_time += dt

        continue

    valid_intervals += 1
    valid_time += dt

    # Assign interval to the preceding frame state.

    if states[i] == "CLOSED":

        closed_time += dt

    else:

        non_closed_time += dt


# --------------------------------------------------
# 7. Calculate PERCLOS estimate
# --------------------------------------------------

if valid_time <= 0:
    raise ValueError(
        "Insufficient valid observation time."
    )

observation_time = (
    timestamps[-1] - timestamps[0]
)

perclos = (
    closed_time / valid_time
) * 100

time_coverage = (
    valid_time / observation_time
) * 100


# --------------------------------------------------
# 8. Consistency checks
# --------------------------------------------------

assert 0 <= perclos <= 100

assert 0 <= time_coverage <= 100.000001

assert np.isclose(
    closed_time + non_closed_time,
    valid_time
)

assert np.isclose(
    valid_time + excluded_time,
    observation_time
)

assert (
    valid_intervals + excluded_intervals
    == len(frames) - 1
)


# --------------------------------------------------
# 9. Display results
# --------------------------------------------------

print("\n--- PERCLOS Calculation Summary ---")

print(f"Session ID: {SESSION_ID}")

print(f"Total frames: {len(frames)}")

print(
    f"Observation time: "
    f"{observation_time:.4f}s"
)

print(
    f"Valid observation time: "
    f"{valid_time:.4f}s"
)

print(
    f"Closed-eye time: "
    f"{closed_time:.4f}s"
)

print(
    f"Non-closed-eye time: "
    f"{non_closed_time:.4f}s"
)

print(
    f"Excluded time: "
    f"{excluded_time:.4f}s"
)

print(f"Large timestamp gaps: {large_gap_count}")

print(
    f"Time coverage: "
    f"{time_coverage:.2f}%"
)

print(
    f"\nEAR-based PERCLOS estimate: "
    f"{perclos:.2f}%"
)

print("\nAll consistency checks passed!")


# --------------------------------------------------
# 10. Save results
# --------------------------------------------------

RESULTS.mkdir(
    parents=True,
    exist_ok=True
)

summary = {
    "session_id": SESSION_ID,
    "source_file": frame_path.name,
    "total_frames": len(frames),
    "observation_time_seconds":
        float(observation_time),
    "valid_observation_time_seconds":
        float(valid_time),
    "closed_eye_time_seconds":
        float(closed_time),
    "non_closed_eye_time_seconds":
        float(non_closed_time),
    "excluded_time_seconds":
        float(excluded_time),
    "valid_intervals": valid_intervals,
    "excluded_intervals": excluded_intervals,
    "large_gap_count": large_gap_count,
    "max_frame_gap_seconds": MAX_FRAME_GAP,
    "time_coverage_percent":
        float(time_coverage),
    "perclos_percent": float(perclos),
    "measurement_method":
        "EAR-based closed-state time percentage",
    "ordinary_blinks_excluded": False,
    "clinical_validation": False
}

summary_path = (
    RESULTS /
    f"perclos_{SESSION_ID}.json"
)

with open(
    summary_path,
    "w",
    encoding="utf-8"
) as file:

    json.dump(summary, file, indent=4)

print("\nResults saved successfully!")
print(summary_path)

print("\nPERCLOS calculation completed!")

#python src/22_perclos_calculation.py