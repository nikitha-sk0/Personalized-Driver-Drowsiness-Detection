
import csv
import json
import numpy as np

from pathlib import Path

PROJECT = Path(__file__).resolve().parent.parent

LOGS = PROJECT / "logs"
RESULTS = PROJECT / "results"
BASELINE = PROJECT / "baseline"

RESULTS.mkdir(parents=True, exist_ok=True)

SESSION_ID = "20261209_165508_620706"

FRAME_FILE = (
    LOGS / f"synchronized_frames_{SESSION_ID}.csv"
)

PROFILE_FILE = (
    BASELINE / "profiles" / "P001" / "profile.json"
)

METADATA_FILE = (
    LOGS / f"synchronized_session_{SESSION_ID}.json"
)

MAX_FRAME_GAP = 0.2

# -----------------------------------------
# 1. Load participant calibration
# -----------------------------------------

with open(PROFILE_FILE, encoding="utf-8") as file:
    profile = json.load(file)

with open(METADATA_FILE, encoding="utf-8") as file:
    metadata = json.load(file)

thresholds = profile["calibration_thresholds"]

OPEN_MEDIAN = thresholds["open_ear_median"]
CLOSED_MEDIAN = thresholds["closed_ear_median"]

CURRENT_OPEN = thresholds["open_threshold"]
CURRENT_CLOSED = thresholds["closed_threshold"]

if metadata["participant_id"] != profile["participant_id"]:
    raise ValueError("Participant mismatch.")

if (
    metadata["calibration_session_id"]
    != profile["calibration_session_id"]
):
    raise ValueError("Calibration mismatch.")

print("\n--- Current Calibration ---")

print("Participant:", profile["participant_id"])
print("Open median:", OPEN_MEDIAN)
print("Closed median:", CLOSED_MEDIAN)
print("Open threshold:", CURRENT_OPEN)
print("Closed threshold:", CURRENT_CLOSED)

# -----------------------------------------
# 2. Load recorded frame data
# -----------------------------------------

with open(
    FRAME_FILE,
    newline="",
    encoding="utf-8-sig"
) as file:

    frames = list(csv.DictReader(file))

print("\nTotal recorded frames:", len(frames))

valid_ears = []

for row in frames:

    if (
        row["valid_measurement"] == "1"
        and row["face_count"] == "1"
        and row["average_ear"]
    ):

        ear = float(row["average_ear"])

        if np.isfinite(ear):
            valid_ears.append(ear)

if not valid_ears:
    raise ValueError("No valid EAR measurements.")

# -----------------------------------------
# 3. EAR distribution
# -----------------------------------------

ear_array = np.array(valid_ears)

distribution = {
    "minimum": float(np.min(ear_array)),
    "maximum": float(np.max(ear_array)),
    "mean": float(np.mean(ear_array)),
    "median": float(np.median(ear_array)),
    "percentile_5": float(
        np.percentile(ear_array, 5)
    ),
    "percentile_10": float(
        np.percentile(ear_array, 10)
    ),
    "percentile_25": float(
        np.percentile(ear_array, 25)
    ),
    "percentile_75": float(
        np.percentile(ear_array, 75)
    ),
    "percentile_95": float(
        np.percentile(ear_array, 95)
    )
}

print("\n--- EAR Distribution ---")
print(json.dumps(distribution, indent=2))

# -----------------------------------------
# 4. Replay threshold combinations
# -----------------------------------------

def evaluate_thresholds(open_threshold, closed_threshold):

    state = "UNKNOWN"

    complete = 0
    partial = 0
    interrupted = 0

    start_time = None
    closed_start = None
    reopening_start = None

    previous_time = None

    closing_times = []
    closed_times = []
    reopening_times = []
    durations = []

    def reset():
        return "UNKNOWN", None, None, None

    for row in frames:

        timestamp = float(row["timestamp_seconds"])

        valid = (
            row["valid_measurement"] == "1"
            and row["face_count"] == "1"
            and bool(row["average_ear"])
        )

        if valid:
            ear = float(row["average_ear"])
            valid = np.isfinite(ear)

        gap = (
            previous_time is not None
            and (
                timestamp - previous_time <= 0
                or timestamp - previous_time > MAX_FRAME_GAP
            )
        )

        previous_time = timestamp

        if gap or not valid:

            if start_time is not None:
                interrupted += 1

            (
                state,
                start_time,
                closed_start,
                reopening_start
            ) = reset()

            if not valid:
                continue

        if state == "UNKNOWN":

            if ear >= open_threshold:
                state = "OPEN"

        elif state == "OPEN":

            if ear < open_threshold:

                start_time = timestamp

                if ear <= closed_threshold:
                    closed_start = timestamp
                    state = "CLOSED"

                else:
                    state = "CLOSING"

        elif state == "CLOSING":

            if ear <= closed_threshold:

                closed_start = timestamp
                state = "CLOSED"

            elif ear >= open_threshold:

                partial += 1

                state = "OPEN"
                start_time = None
                closed_start = None

        elif state == "CLOSED":

            if ear > closed_threshold:

                reopening_start = timestamp

                if ear >= open_threshold:

                    closing_times.append(
                        closed_start - start_time
                    )

                    closed_times.append(
                        reopening_start - closed_start
                    )

                    reopening_times.append(0.0)

                    durations.append(
                        timestamp - start_time
                    )

                    complete += 1

                    state = "OPEN"
                    start_time = None
                    closed_start = None
                    reopening_start = None

                else:
                    state = "REOPENING"

        elif state == "REOPENING":

            if ear >= open_threshold:

                closing_times.append(
                    closed_start - start_time
                )

                closed_times.append(
                    reopening_start - closed_start
                )

                reopening_times.append(
                    timestamp - reopening_start
                )

                durations.append(
                    timestamp - start_time
                )

                complete += 1

                state = "OPEN"
                start_time = None
                closed_start = None
                reopening_start = None

            elif ear <= closed_threshold:

                interrupted += 1

                (
                    state,
                    start_time,
                    closed_start,
                    reopening_start
                ) = reset()

    if start_time is not None:
        interrupted += 1

    attempts = complete + partial + interrupted

    def average(values):

        if not values:
            return None

        return float(np.mean(values))

    return {
        "open_threshold": round(open_threshold, 6),
        "closed_threshold": round(closed_threshold, 6),
        "complete_events": complete,
        "partial_events": partial,
        "interrupted_events": interrupted,
        "rejected_events": partial + interrupted,
        "rejection_percent": (
            round(
                (partial + interrupted)
                / attempts * 100, 2
            )
            if attempts else None
        ),
        "mean_closing_seconds":
            average(closing_times),
        "mean_closed_seconds":
            average(closed_times),
        "mean_reopening_seconds":
            average(reopening_times),
        "mean_event_duration_seconds":
            average(durations),
        "closing_over_0_5_seconds": sum(
            value > 0.5
            for value in closing_times
        ),
        "prolonged_closures": sum(
            value >= 1.0
            for value in closed_times
        )
    }

# -----------------------------------------
# 5. Compare threshold candidates
# -----------------------------------------

ear_range = OPEN_MEDIAN - CLOSED_MEDIAN

if ear_range <= 0:
    raise ValueError("Invalid calibration range.")

candidates = [
    ("CURRENT", CURRENT_OPEN, CURRENT_CLOSED)
]

for open_fraction in [0.65, 0.75, 0.80]:

    for closed_fraction in [0.30, 0.40, 0.50]:

        open_threshold = (
            CLOSED_MEDIAN
            + open_fraction * ear_range
        )

        closed_threshold = (
            CLOSED_MEDIAN
            + closed_fraction * ear_range
        )

        if closed_threshold < open_threshold:

            name = (
                f"OPEN_{open_fraction:.2f}"
                f"_CLOSED_{closed_fraction:.2f}"
            )

            candidates.append(
                (
                    name,
                    open_threshold,
                    closed_threshold
                )
            )

comparisons = []

print("\n--- Threshold Comparison ---")

for name, open_threshold, closed_threshold in candidates:

    result = evaluate_thresholds(
        open_threshold,
        closed_threshold
    )

    result["candidate"] = name

    comparisons.append(result)

    print(
        f"\n{name}"
        f"\nOpen: {open_threshold:.4f}"
        f" | Closed: {closed_threshold:.4f}"
        f"\nComplete: {result['complete_events']}"
        f" | Rejected: {result['rejected_events']}"
        f"\nLong closing transitions: "
        f"{result['closing_over_0_5_seconds']}"
    )

# -----------------------------------------
# 6. Save diagnostic report
# -----------------------------------------

report = {
    "participant_id": profile["participant_id"],
    "session_id": SESSION_ID,
    "total_frames": len(frames),
    "valid_ear_measurements": len(valid_ears),
    "ear_distribution": distribution,
    "threshold_comparisons": comparisons,
    "measurement_method":
        "Offline frame-based threshold replay",
    "ground_truth_available": False,
    "thresholds_modified": False,
    "baseline_accepted": False
}

report_path = (
    RESULTS
    / f"ear_threshold_analysis_{SESSION_ID}.json"
)

report_path.write_text(
    json.dumps(report, indent=2),
    encoding="utf-8"
)

print("\n--- Analysis Completed ---")
print("Threshold combinations:", len(comparisons))
print("Calibration modified: No")
print("Baseline accepted: No")
print("Report saved:", report_path)

#python -m py_compile src/32_ear_threshold_analysis.py
#python src/32_ear_threshold_analysis.py