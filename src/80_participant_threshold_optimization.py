
import csv
import json
import importlib
import math

from pathlib import Path
from collections import Counter

ROOT = Path(__file__).resolve().parent.parent

PARTICIPANT = "P002"
SESSION = "20261215_145202_427203"

BASELINE_FILE = (
    ROOT / "baseline" / "profiles" / PARTICIPANT
    / "generated_baselines"
    / "personalized_baseline_v2.json"
)

FRAME_FILE = (
    ROOT / "logs" / "MultiParticipant_V3"
    / PARTICIPANT
    / f"live_monitoring_frames_{SESSION}.csv"
)

baseline = json.loads(
    BASELINE_FILE.read_text(encoding="utf-8")
)

config = baseline["configuration"]

original_open = config["open_threshold"]
original_closed = config["closed_threshold"]

max_gap = config["max_frame_gap_seconds"]
timeout = config["max_transition_seconds"]

module = importlib.import_module(
    "50_refined_blink_detector"
)

with FRAME_FILE.open(
    newline="", encoding="utf-8-sig"
) as file:
    frames = list(csv.DictReader(file))


def replay(open_threshold, closed_threshold):

    detector = module.BlinkDetector(
        open_threshold=open_threshold,
        closed_threshold=closed_threshold,
        max_frame_gap=max_gap,
        max_transition_time=timeout
    )

    events = []
    intervals = []

    previous = None
    state_counts = Counter()

    valid_time = 0.0
    known_time = 0.0

    for row in frames:

        timestamp = float(row["timestamp_seconds"])

        valid = (
            row["valid_measurement"] == "1"
            and row["face_count"] == "1"
            and bool(row["average_ear"])
        )

        ear = float(row["average_ear"]) if valid else None

        valid = valid and math.isfinite(ear)

        if not valid:
            ear = None

        event = detector.update(ear, timestamp)

        state = detector.state

        state_counts[state] += 1

        if event is not None:
            events.append(event)

        if previous is not None:

            prev_time, prev_valid, prev_state = previous

            gap = timestamp - prev_time

            if (
                valid and prev_valid
                and 0 < gap <= max_gap
            ):

                valid_time += gap

                known = prev_state != "UNKNOWN"

                if known:
                    known_time += gap

                intervals.append(
                    (prev_time, timestamp, known)
                )

        previous = (timestamp, valid, state)

    detector.reset()

    duration = (
        float(frames[-1]["timestamp_seconds"])
        - float(frames[0]["timestamp_seconds"])
    )

    attempts = len(events) + detector.rejected_count

    prolonged = [
        event for event in events
        if event["closed_eye_time"] >= 1.0
    ]

    # Evaluate full 300-second windows.
    window_results = []

    for end in range(300, 360, 5):

        start = end - 300

        window_valid = 0.0
        window_known = 0.0

        for left, right, known in intervals:

            overlap = max(
                0.0,
                min(right, end) - max(left, start)
            )

            window_valid += overlap

            if known:
                window_known += overlap

        valid_percent = 100 * window_valid / 300
        known_percent = 100 * window_known / 300

        window_results.append({
            "window_end": end,
            "valid_coverage": valid_percent,
            "known_coverage": known_percent,
            "passed": (
                valid_percent >= 90
                and known_percent >= 90
            )
        })

    return {
        "open_threshold": open_threshold,
        "closed_threshold": closed_threshold,
        "valid_coverage": 100 * valid_time / duration,
        "known_coverage": 100 * known_time / duration,
        "minimum_window_known_coverage": min(
            w["known_coverage"]
            for w in window_results
        ),
        "windows_passed": sum(
            w["passed"] for w in window_results
        ),
        "complete_events": len(events),
        "rejected_events": detector.rejected_count,
        "rejection_percent": (
            100 * detector.rejected_count / attempts
            if attempts else 0
        ),
        "unknown_frames": state_counts["UNKNOWN"],
        "prolonged_closures": len(prolonged),
        "prolonged_events": [
            {
                "start": round(e["start_time"], 3),
                "end": round(e["end_time"], 3),
                "closed_duration": round(
                    e["closed_eye_time"], 3
                )
            }
            for e in prolonged
        ],
        "rejection_reasons": dict(
            detector.rejection_reasons
        ),
        "window_results": window_results
    }


print("=" * 70)
print("P002 - OFFLINE THRESHOLD OPTIMIZATION")
print("=" * 70)

print("Total frames:", len(frames))
print("Original open threshold:", original_open)
print("Original closed threshold:", original_closed)

reference = replay(original_open, original_closed)

print("\n--- ORIGINAL CONFIGURATION ---")
print(json.dumps(reference, indent=2))

results = []

# Exploratory threshold adjustments.
# No calibration or baseline files are modified.

open_offsets = [0.0, -0.01, -0.02, -0.03, -0.04]
closed_offsets = [0.0, 0.01, 0.02, 0.03, 0.04]

for open_offset in open_offsets:

    for closed_offset in closed_offsets:

        open_t = original_open + open_offset
        closed_t = original_closed + closed_offset

        if open_t - closed_t < 0.03:
            continue

        result = replay(open_t, closed_t)

        result["original_configuration"] = (
            open_offset == 0
            and closed_offset == 0
        )

        results.append(result)

results.sort(
    key=lambda r: (
        r["windows_passed"],
        r["minimum_window_known_coverage"],
        -r["rejection_percent"]
    ),
    reverse=True
)

print("\n--- CONFIGURATION COMPARISON ---")

print(
    f"{'OPEN':>8} {'CLOSED':>8} "
    f"{'KNOWN%':>9} {'MIN300%':>9} "
    f"{'PASS':>6} {'EVENTS':>7} "
    f"{'REJECT%':>9} {'LONG':>5}"
)

for result in results:

    print(
        f"{result['open_threshold']:8.4f} "
        f"{result['closed_threshold']:8.4f} "
        f"{result['known_coverage']:9.2f} "
        f"{result['minimum_window_known_coverage']:9.2f} "
        f"{result['windows_passed']:3d}/12 "
        f"{result['complete_events']:7d} "
        f"{result['rejection_percent']:9.2f} "
        f"{result['prolonged_closures']:5d}"
    )

print("\n--- TOP THREE EXPLORATORY CONFIGURATIONS ---")

for result in results[:3]:
    print(json.dumps(result, indent=2))

print("\nConfigurations tested:", len(results))

print("\nCalibration modified: NO")
print("Baseline modified: NO")
print("Existing detector modified: NO")
print("Webcam opened: NO")
print("New thresholds activated: NO")
print("Ground truth available: NO")

print("\nOFFLINE OPTIMIZATION COMPLETED")
