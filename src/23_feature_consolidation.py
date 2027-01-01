import json
import math
from pathlib import Path

import pandas as pd


# 1. Project paths

PROJECT_DIR = Path(__file__).resolve().parent.parent
RESULTS_DIR = PROJECT_DIR / "results"

SESSION_ID = "20261209_151546_109193"


# 2. Required input files

events_path = RESULTS_DIR / (
    f"classified_sync_events_{SESSION_ID}.csv"
)

rate_path = RESULTS_DIR / (
    f"blink_rate_{SESSION_ID}.json"
)

variability_path = RESULTS_DIR / (
    f"blink_variability_{SESSION_ID}.json"
)

perclos_path = RESULTS_DIR / (
    f"perclos_{SESSION_ID}.json"
)

required_files = [
    events_path,
    rate_path,
    variability_path,
    perclos_path
]

print("\n--- Checking Required Files ---")

for path in required_files:
    if not path.exists():
        raise FileNotFoundError(path)

    print(f"Found: {path.name}")


# 3. Load input data

events = pd.read_csv(events_path)

with open(rate_path, "r", encoding="utf-8") as f:
    rate = json.load(f)

with open(variability_path, "r", encoding="utf-8") as f:
    variability = json.load(f)

with open(perclos_path, "r", encoding="utf-8") as f:
    perclos = json.load(f)


# 4. Verify session consistency

for data in [rate, variability, perclos]:
    if data["session_id"] != SESSION_ID:
        raise ValueError("Session ID mismatch!")

print("\nSession IDs verified successfully!")


# 5. Select ordinary blink candidates

blinks = events[
    events["event_type"] == "BLINK_CANDIDATE"
].copy()

blink_count = len(blinks)

if blink_count < 2:
    raise ValueError("Insufficient blink candidates!")

if blink_count != rate["blink_count"]:
    raise ValueError("Blink rate count mismatch!")

if blink_count != variability["blink_count"]:
    raise ValueError("Blink variability count mismatch!")

if len(events) != rate["total_completed_events"]:
    raise ValueError("Completed event count mismatch!")

print(f"Total completed events: {len(events)}")
print(f"Blink candidates: {blink_count}")


# 6. Validate event measurements

duration_columns = [
    "blink_duration",
    "closing_time",
    "reopening_time",
    "closed_eye_time"
]

for column in duration_columns:
    values = pd.to_numeric(
        blinks[column], errors="raise"
    )

    if not values.map(math.isfinite).all():
        raise ValueError(f"Invalid values in {column}")

    if (values < 0).any():
        raise ValueError(f"Negative values in {column}")

    blinks[column] = values


# 7. Consolidate eight parameters

features = {
    "blink_duration_seconds": float(
        blinks["blink_duration"].mean()
    ),

    "eye_closing_time_seconds": float(
        blinks["closing_time"].mean()
    ),

    "eye_reopening_time_seconds": float(
        blinks["reopening_time"].mean()
    ),

    "closed_eye_time_seconds": float(
        blinks["closed_eye_time"].mean()
    ),

    "long_closure_count": int(
        rate["long_closure_count"]
    ),

    "blink_rate_per_minute": float(
        rate["blink_rate_per_minute"]
    ),

    "blink_variability_seconds": float(
        variability["blink_variability_seconds"]
    ),

    "perclos_percent": float(
        perclos["perclos_percent"]
    )
}


# 8. Validate consolidated parameters

for name, value in features.items():
    if not math.isfinite(value) or value < 0:
        raise ValueError(f"Invalid feature: {name}")

expected_duration = (
    features["eye_closing_time_seconds"]
    + features["closed_eye_time_seconds"]
    + features["eye_reopening_time_seconds"]
)

if not math.isclose(
    features["blink_duration_seconds"],
    expected_duration,
    abs_tol=0.001
):
    raise ValueError("Blink duration consistency failed!")

if not math.isclose(
    features["blink_duration_seconds"],
    variability["mean_blink_duration_seconds"],
    abs_tol=0.000001
):
    raise ValueError("Mean blink duration mismatch!")

if not math.isclose(
    features["blink_variability_seconds"],
    float(blinks["blink_duration"].std(ddof=0)),
    abs_tol=0.000001
):
    raise ValueError("Blink variability mismatch!")

if not 0 <= features["perclos_percent"] <= 100:
    raise ValueError("Invalid PERCLOS percentage!")

valid_time = float(
    perclos["valid_observation_time_seconds"]
)

if valid_time <= 0:
    raise ValueError("No valid observation time!")

if not math.isclose(
    valid_time,
    rate["valid_observation_time_seconds"],
    abs_tol=0.000001
):
    raise ValueError("Observation time mismatch!")

expected_rate = blink_count * 60 / valid_time

if not math.isclose(
    features["blink_rate_per_minute"],
    expected_rate,
    abs_tol=0.000001
):
    raise ValueError("Blink rate consistency failed!")

expected_perclos = (
    perclos["closed_eye_time_seconds"]
    / valid_time
) * 100

if not math.isclose(
    features["perclos_percent"],
    expected_perclos,
    abs_tol=0.000001
):
    raise ValueError("PERCLOS consistency failed!")

print("\nAll feature consistency checks passed!")


# 9. Add session metadata

metadata = {
    "session_id": SESSION_ID,
    "blink_count": blink_count,
    "total_completed_events": len(events),
    "valid_observation_time_seconds": valid_time,
    "time_coverage_percent": float(
        perclos["time_coverage_percent"]
    ),
    "measurement_method": "MediaPipe EAR",
    "perclos_method": perclos["measurement_method"],
    "ordinary_blinks_excluded_from_perclos": False,
    "short_closure_threshold": rate[
        "short_closure_threshold"
    ],
    "long_closure_threshold": rate[
        "long_closure_threshold"
    ],
    "baseline_eligible": False,
    "clinical_validation": False
}


# 10. Save consolidated JSON

json_output = RESULTS_DIR / (
    f"eight_parameters_{SESSION_ID}.json"
)

output = {
    "metadata": metadata,
    "features": features
}

with open(json_output, "w", encoding="utf-8") as f:
    json.dump(output, f, indent=4, allow_nan=False)


# 11. Save consolidated CSV

csv_output = RESULTS_DIR / (
    f"eight_parameters_{SESSION_ID}.csv"
)

row = {
    "session_id": SESSION_ID,
    **features,
    "time_coverage_percent": metadata[
        "time_coverage_percent"
    ],
    "valid_observation_time_seconds": valid_time,
    "baseline_eligible": False
}

pd.DataFrame([row]).to_csv(
    csv_output,
    index=False
)


# 12. Display final results

print("\n--- Eight-Parameter Feature Summary ---")

for number, (name, value) in enumerate(
    features.items(), start=1
):
    print(f"{number}. {name}: {value:.6f}")

print("\n--- Measurement Quality ---")

print(
    f"Time coverage: "
    f"{metadata['time_coverage_percent']:.2f}%"
)

print(f"Valid observation time: {valid_time:.4f}s")

print("Baseline eligible: No")

print("\nResults saved successfully!")

print(json_output)
print(csv_output)

print("\nEight-parameter consolidation completed!")

#python src/23_feature_consolidation.py