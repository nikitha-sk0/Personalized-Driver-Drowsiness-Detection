import json
import csv
import math
import shutil

from pathlib import Path
from datetime import datetime


# ==========================================
# 1. CONFIGURATION
# ==========================================

PARTICIPANT_ID = "P001"

SESSION_ID = "20261209_161539_152201"

EXPECTED_BLINKS = 10
EXPECTED_LONG_CLOSURES = 3

SHORT_THRESHOLD = 0.5
LONG_THRESHOLD = 1.0

MINIMUM_COVERAGE = 90.0
TOLERANCE = 0.00001

project_path = Path(__file__).resolve().parent.parent

logs_path = project_path / "logs"
results_path = project_path / "results"

participant_path = (
    project_path
    / "baseline"
    / "profiles"
    / PARTICIPANT_ID
)

profile_path = participant_path / "profile.json"

metadata_path = (
    logs_path
    / f"synchronized_session_{SESSION_ID}.json"
)

results_path.mkdir(parents=True, exist_ok=True)


# ==========================================
# 2. LOAD PARTICIPANT AND SESSION
# ==========================================

with open(profile_path, encoding="utf-8") as file:
    profile = json.load(file)

with open(metadata_path, encoding="utf-8") as file:
    metadata = json.load(file)

if profile["participant_id"] != PARTICIPANT_ID:
    raise ValueError("Participant ID mismatch.")

if not profile["consent_confirmed"]:
    raise ValueError("Participant consent is required.")

if metadata["session_id"] != SESSION_ID:
    raise ValueError("Session ID mismatch.")

calibration_path = (
    project_path / profile["calibration_file"]
)

with open(calibration_path, encoding="utf-8") as file:
    calibration = json.load(file)

event_path = logs_path / metadata["event_file"]

with open(event_path, encoding="utf-8", newline="") as file:
    events = list(csv.DictReader(file))


# ==========================================
# 3. VERIFY CALIBRATION
# ==========================================

thresholds = profile["calibration_thresholds"]

calibration_match = (
    calibration_path.name
    == metadata["calibration_file"]
)

threshold_match = all(
    math.isclose(
        float(thresholds[key]),
        float(metadata[key]),
        rel_tol=0,
        abs_tol=TOLERANCE
    )
    and math.isclose(
        float(calibration[key]),
        float(metadata[key]),
        rel_tol=0,
        abs_tol=TOLERANCE
    )
    for key in ["open_threshold", "closed_threshold"]
)

threshold_order_valid = (
    0 <= metadata["closed_threshold"]
    < metadata["open_threshold"]
)


# ==========================================
# 4. VALIDATE EVENT TIMESTAMPS
# ==========================================

valid_events = 0
invalid_events = 0

blink_count = 0
extended_closures = 0
long_closure_count = 0

previous_end = -1.0

for event in events:

    t1 = float(event["start_time"])
    t2 = float(event["closed_start"])
    t3 = float(event["reopening_start"])
    t4 = float(event["end_time"])

    closing = float(event["closing_time"])
    closed = float(event["closed_eye_time"])
    reopening = float(event["reopening_time"])
    duration = float(event["blink_duration"])

    values = [
        t1, t2, t3, t4,
        closing, closed, reopening, duration
    ]

    finite_values = all(
        math.isfinite(value) for value in values
    )

    ordered = (
        0 <= t1 <= t2 <= t3 <= t4
        and t1 >= previous_end
        and t4 <= metadata["duration_seconds"] + TOLERANCE
    )

    duration_checks = [
        abs(closing - (t2 - t1)) <= TOLERANCE,
        abs(closed - (t3 - t2)) <= TOLERANCE,
        abs(reopening - (t4 - t3)) <= TOLERANCE,
        abs(duration - (t4 - t1)) <= TOLERANCE,
        abs(duration - (closing + closed + reopening))
        <= TOLERANCE
    ]

    if not (
        finite_values
        and ordered
        and all(duration_checks)
        and min(closing, closed, reopening) >= 0
        and duration > 0
    ):
        invalid_events += 1
        continue

    valid_events += 1
    previous_end = t4

    if closed >= LONG_THRESHOLD:
        long_closure_count += 1

    elif closed >= SHORT_THRESHOLD:
        extended_closures += 1

    else:
        blink_count += 1


# ==========================================
# 5. MEASUREMENT COVERAGE
# ==========================================

total_frames = metadata["total_frames"]
valid_frames = metadata["valid_frames"]

if not 0 < total_frames:
    raise ValueError("No recorded frames.")

if not 0 <= valid_frames <= total_frames:
    raise ValueError("Invalid frame counts.")

coverage = valid_frames / total_frames * 100

expected_total = (
    EXPECTED_BLINKS + EXPECTED_LONG_CLOSURES
)

event_count_match = (
    len(events) == metadata["complete_events"]
    == expected_total
)

classification_match = (
    blink_count == EXPECTED_BLINKS
    and long_closure_count == EXPECTED_LONG_CLOSURES
    and extended_closures == 0
)


# ==========================================
# 6. CONTROLLED TEST DECISION
# ==========================================

checks = {
    "calibration_file_match": calibration_match,
    "threshold_match": threshold_match,
    "threshold_order_valid": threshold_order_valid,
    "event_count_match": event_count_match,
    "event_timestamps_valid": invalid_events == 0,
    "classification_count_match": classification_match,
    "minimum_frame_coverage_met": (
        coverage >= MINIMUM_COVERAGE
    )
}

test_passed = all(checks.values())

status = (
    "CONTROLLED_TEST_PASSED"
    if test_passed
    else "CONTROLLED_TEST_FAILED"
)


# ==========================================
# 7. CREATE VALIDATION REPORT
# ==========================================

report = {
    "participant_id": PARTICIPANT_ID,
    "session_id": SESSION_ID,
    "validated_at": datetime.now().isoformat(),
    "calibration_file": metadata["calibration_file"],
    "open_threshold": metadata["open_threshold"],
    "closed_threshold": metadata["closed_threshold"],

    "expected_blinks": EXPECTED_BLINKS,
    "detected_blink_candidates": blink_count,

    "expected_long_closures": EXPECTED_LONG_CLOSURES,
    "detected_long_closures": long_closure_count,

    "extended_closures": extended_closures,
    "expected_total_events": expected_total,
    "detected_total_events": len(events),

    "valid_events": valid_events,
    "invalid_events": invalid_events,
    "rejected_events": metadata["rejected_events"],

    "total_frames": total_frames,
    "valid_frames": valid_frames,
    "frame_coverage_percent": coverage,

    "checks": checks,
    "validation_status": status,

    "event_level_ground_truth_available": False,
    "rejection_analysis_pending": True,
    "clinical_validation": False,
    "baseline_eligible": False,

    "limitations": [
        "Controlled test count agreement only.",
        "Individual events were not independently annotated.",
        "Rejected event causes require further investigation.",
        "Frame coverage is not detection accuracy.",
        "Not validated for real-world driving safety."
    ]
}

report_path = (
    results_path
    / f"calibration_validation_{PARTICIPANT_ID}_{SESSION_ID}.json"
)

with open(report_path, "w", encoding="utf-8") as file:
    json.dump(report, file, indent=4)


# ==========================================
# 8. UPDATE PARTICIPANT PROFILE
# ==========================================

if test_passed:

    backup_id = datetime.now().strftime(
        "%Y%m%d_%H%M%S_%f"
    )

    backup_path = (
        participant_path
        / f"profile_backup_{backup_id}.json"
    )

    shutil.copy2(profile_path, backup_path)

    profile["calibration_status"] = status

    profile["calibration_validation_session"] = SESSION_ID

    profile["calibration_validation_report"] = (
        report_path.relative_to(project_path).as_posix()
    )

    profile["calibration_validated_at"] = (
        datetime.now().isoformat()
    )

    profile["clinical_validation"] = False

    temporary_path = profile_path.with_suffix(".tmp")

    with open(temporary_path, "w", encoding="utf-8") as file:
        json.dump(profile, file, indent=4)

    temporary_path.replace(profile_path)

    print("Participant profile updated successfully!")
    print("Backup saved to:", backup_path)

else:
    print("Validation failed. Profile was not modified.")


# ==========================================
# 9. DISPLAY FINAL RESULTS
# ==========================================

print("\n--- Calibration Validation Summary ---")

print("Participant:", PARTICIPANT_ID)
print("Expected blinks:", EXPECTED_BLINKS)
print("Detected blink candidates:", blink_count)

print("Expected long closures:", EXPECTED_LONG_CLOSURES)
print("Detected long closures:", long_closure_count)

print("Valid events:", valid_events)
print("Invalid events:", invalid_events)
print("Rejected events:", metadata["rejected_events"])

print(f"Frame coverage: {coverage:.2f}%")

print("\n--- Validation Checks ---")

for name, passed in checks.items():
    print(f"{name}: {'PASS' if passed else 'FAIL'}")

print("\nCalibration status:", status)
print("Baseline status:", profile["baseline_status"])
print("Clinical validation: False")

print("\nValidation report saved to:")
print(report_path)

print("\nCalibration validation completed!")

#python src/27_calibration_validation.py