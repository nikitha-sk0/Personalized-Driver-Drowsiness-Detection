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

RESULTS.mkdir(exist_ok=True)

SESSION_ID = "20261209_151546_109193"


# --------------------------------------------------
# 2. Load synchronized session data
# --------------------------------------------------

session_path = LOGS / f"synchronized_session_{SESSION_ID}.json"

with open(session_path, "r", encoding="utf-8") as file:
    session = json.load(file)

frames = pd.read_csv(LOGS / session["frame_file"])
events = pd.read_csv(LOGS / session["event_file"])

if session["session_id"] != SESSION_ID:
    raise ValueError("Session ID mismatch.")

if not frames["session_id"].astype(str).eq(SESSION_ID).all():
    raise ValueError("Frame session ID mismatch.")

if len(frames) != session["total_frames"]:
    raise ValueError("Frame count mismatch.")

if len(events) != session["complete_events"]:
    raise ValueError("Event count mismatch.")

print("Synchronized data loaded successfully!")


# --------------------------------------------------
# 3. Closure classification thresholds
# --------------------------------------------------

SHORT_CLOSURE_THRESHOLD = 0.5
LONG_CLOSURE_THRESHOLD = 1.0

MAX_FRAME_GAP = session["max_frame_gap_seconds"]


# --------------------------------------------------
# 4. Calculate valid observation time
# --------------------------------------------------

timestamps = frames["timestamp_seconds"].to_numpy(
    dtype=float
)

valid = (
    pd.to_numeric(
        frames["valid_measurement"],
        errors="coerce"
    ).eq(1)
    & frames["current_state"].isin(
        ["OPEN", "CLOSING", "CLOSED", "REOPENING"]
    )
).to_numpy()

if not np.isfinite(timestamps).all():
    raise ValueError("Invalid timestamps.")

intervals = np.diff(timestamps)

if np.any(intervals <= 0):
    raise ValueError("Timestamps are not increasing.")

valid_intervals = (
    valid[:-1]
    & valid[1:]
    & (intervals <= MAX_FRAME_GAP)
)

valid_time = float(intervals[valid_intervals].sum())

observation_time = float(
    timestamps[-1] - timestamps[0]
)

if valid_time <= 0 or observation_time <= 0:
    raise ValueError("Insufficient valid observation time.")

time_coverage = (
    valid_time / observation_time
) * 100


# --------------------------------------------------
# 5. Classify completed eye events
# --------------------------------------------------

def classify_event(closed_time):

    if closed_time < SHORT_CLOSURE_THRESHOLD:
        return "BLINK_CANDIDATE"

    elif closed_time < LONG_CLOSURE_THRESHOLD:
        return "EXTENDED_CLOSURE"

    else:
        return "PROLONGED_CLOSURE"


closed_times = events["closed_eye_time"].to_numpy(
    dtype=float
)

if not np.isfinite(closed_times).all():
    raise ValueError("Invalid closure durations.")

if np.any(closed_times < 0):
    raise ValueError("Negative closure durations.")

events["event_type"] = events[
    "closed_eye_time"
].apply(classify_event)

blink_count = int(
    (events["event_type"] == "BLINK_CANDIDATE").sum()
)

extended_count = int(
    (events["event_type"] == "EXTENDED_CLOSURE").sum()
)

long_closure_count = int(
    (events["event_type"] == "PROLONGED_CLOSURE").sum()
)


# --------------------------------------------------
# 6. Calculate blink rate
# --------------------------------------------------

blink_rate = (blink_count / valid_time) * 60


# --------------------------------------------------
# 7. Display results
# --------------------------------------------------

print("\n--- Blink Rate Summary ---")

print(f"Session ID: {SESSION_ID}")
print(f"Total completed events: {len(events)}")
print(f"Blink candidates: {blink_count}")
print(f"Extended closures: {extended_count}")
print(f"Prolonged closures: {long_closure_count}")

print(
    f"Observation duration: "
    f"{observation_time:.4f} seconds"
)

print(
    f"Valid observation time: "
    f"{valid_time:.4f} seconds"
)

print(
    f"Time coverage: "
    f"{time_coverage:.2f}%"
)

print(
    f"\nBlink rate: "
    f"{blink_rate:.2f} blinks/minute"
)


# --------------------------------------------------
# 8. Save results
# --------------------------------------------------

summary = {
    "session_id": SESSION_ID,
    "total_completed_events": len(events),
    "blink_count": blink_count,
    "extended_closures": extended_count,
    "long_closure_count": long_closure_count,
    "observation_time_seconds": observation_time,
    "valid_observation_time_seconds": valid_time,
    "time_coverage_percent": time_coverage,
    "blink_rate_per_minute": blink_rate,
    "short_closure_threshold": SHORT_CLOSURE_THRESHOLD,
    "long_closure_threshold": LONG_CLOSURE_THRESHOLD,
    "max_frame_gap_seconds": MAX_FRAME_GAP
}

summary_path = RESULTS / f"blink_rate_{SESSION_ID}.json"

with open(summary_path, "w", encoding="utf-8") as file:
    json.dump(summary, file, indent=4)

events_path = RESULTS / f"classified_sync_events_{SESSION_ID}.csv"

events.to_csv(events_path, index=False)

print("\nResults saved successfully!")
print(summary_path)
print(events_path)

print("\nBlink rate calculation completed!")
#python src/20_blink_rate.py