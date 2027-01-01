
import csv
import json
import importlib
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

module = importlib.import_module(
    "50_refined_blink_detector"
)

detector = module.BlinkDetector(
    open_threshold=config["open_threshold"],
    closed_threshold=config["closed_threshold"],
    max_frame_gap=config["max_frame_gap_seconds"],
    max_transition_time=config["max_transition_seconds"]
)

with FRAME_FILE.open(
    newline="", encoding="utf-8-sig"
) as file:
    frames = list(csv.DictReader(file))

state_counts = Counter()
unknown_ear_counts = Counter()
unknown_entries = Counter()

events = []
state_mismatches = 0
previous = None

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

    old_state = detector.state

    event = detector.update(ear, timestamp)

    state = detector.state
    state_counts[state] += 1

    if state != row["eye_state"]:
        state_mismatches += 1

    if event is not None:
        events.append(event)

    if state == "UNKNOWN":

        if old_state != "UNKNOWN":
            unknown_entries[old_state] += 1

        if not valid:
            unknown_ear_counts["INVALID"] += 1

        elif ear <= config["closed_threshold"]:
            unknown_ear_counts["BELOW_CLOSED"] += 1

        elif ear >= config["open_threshold"]:
            unknown_ear_counts["ABOVE_OPEN"] += 1

        else:
            unknown_ear_counts["BETWEEN_THRESHOLDS"] += 1

    if previous is not None:

        prev_time, prev_valid, prev_state = previous

        gap = timestamp - prev_time

        if (
            valid and prev_valid
            and 0 < gap <= config["max_frame_gap_seconds"]
        ):
            valid_time += gap

            if prev_state != "UNKNOWN":
                known_time += gap

    previous = (timestamp, valid, state)

detector.reset()

duration = (
    float(frames[-1]["timestamp_seconds"])
    - float(frames[0]["timestamp_seconds"])
)

print("=" * 60)
print("P002 - OFFLINE EYE STATE DIAGNOSTICS")
print("=" * 60)

print("\nTotal frames:", len(frames))
print("Open threshold:", config["open_threshold"])
print("Closed threshold:", config["closed_threshold"])

print("\n--- REPLAY STATE DISTRIBUTION ---")

for state, count in state_counts.items():
    print(state, ":", count)

print("\n--- UNKNOWN EAR DISTRIBUTION ---")

for reason, count in unknown_ear_counts.items():
    print(reason, ":", count)

print("\n--- STATES ENTERING UNKNOWN ---")

for state, count in unknown_entries.items():
    print(state, ":", count)

print("\n--- EVENT REJECTION REASONS ---")

for reason, count in detector.rejection_reasons.items():
    print(reason, ":", count)

print("\n--- REPLAY SUMMARY ---")

print("Completed events:", len(events))
print("Rejected events:", detector.rejected_count)
print("Recovered reopenings:", detector.recovered_reopenings)
print("State mismatches:", state_mismatches)

print("Recording duration:", round(duration, 2))
print("Valid observation seconds:", round(valid_time, 2))
print("Known state seconds:", round(known_time, 2))

print(
    "Valid time coverage:",
    round(100 * valid_time / duration, 2), "%"
)

print(
    "Known state coverage:",
    round(100 * known_time / duration, 2), "%"
)

print("\nWebcam opened: NO")
print("Calibration modified: NO")
print("Baseline modified: NO")
print("Existing detector modified: NO")

print("\nDIAGNOSTICS COMPLETED")
