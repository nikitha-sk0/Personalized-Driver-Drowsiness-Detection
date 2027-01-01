import csv
import json
import math
import hashlib

from pathlib import Path
from datetime import datetime

from participant_manager import (
    select_participant,
    get_participant_paths
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent

MINIMUM_COVERAGE = 90.0
EXPECTED_BLINKS = 10
EXPECTED_LONG_CLOSURES = 3
TOLERANCE = 0.00001


def read_json(path):
    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def read_csv(path):
    with path.open("r", encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))


def file_hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def get_latest_session(participant_dir):

    validation_dir = participant_dir / "controlled_validation"

    if not validation_dir.is_dir():
        raise ValueError("No controlled recordings available.")

    sessions = sorted(
        [
            path for path in validation_dir.iterdir()
            if path.is_dir()
            and not path.is_symlink()
            and (path / "session_metadata.json").is_file()
        ],
        key=lambda path: path.name,
        reverse=True
    )

    if not sessions:
        raise ValueError("No recording sessions found.")

    return sessions[0]


def validate_events(events, duration):

    timing_valid = True
    classification_valid = True

    short_count = 0
    extended_count = 0
    long_count = 0

    previous_end = 0.0

    for event in events:

        try:
            start = float(event["start_time"])
            closed_start = float(event["closed_start"])
            reopening_start = float(event["reopening_start"])
            end = float(event["end_time"])

            closing = float(event["closing_time"])
            closed = float(event["closed_eye_time"])
            reopening = float(event["reopening_time"])
            total = float(event["blink_duration"])

            values = [
                start, closed_start, reopening_start,
                end, closing, closed, reopening, total
            ]

            if not all(math.isfinite(v) for v in values):
                timing_valid = False
                classification_valid = False
                continue

            if not (
                0 <= start <= closed_start
                <= reopening_start <= end
                <= duration + TOLERANCE
            ):
                timing_valid = False

            if start < previous_end - TOLERANCE:
                timing_valid = False

            if min(closing, closed, reopening) < 0:
                timing_valid = False

            if total <= 0:
                timing_valid = False

            calculations = [
                (closing, closed_start - start),
                (closed, reopening_start - closed_start),
                (reopening, end - reopening_start),
                (total, end - start),
                (total, closing + closed + reopening)
            ]

            for recorded, calculated in calculations:
                if abs(recorded - calculated) > TOLERANCE:
                    timing_valid = False

            previous_end = end

            if closed < 0:
                classification_valid = False
            elif closed < 0.5:
                short_count += 1
            elif closed < 1.0:
                extended_count += 1
            else:
                long_count += 1

        except (ValueError, KeyError, TypeError):
            timing_valid = False
            classification_valid = False

    return {
        "timing_valid": timing_valid,
        "classification_valid": classification_valid,
        "short_closures": short_count,
        "extended_closures": extended_count,
        "long_closures": long_count
    }


def validate_frames(frames, participant_id, session_id, duration):

    valid_count = 0
    ownership_valid = True
    timestamps_valid = True
    measurements_valid = True

    previous_timestamp = -1.0

    for index, frame in enumerate(frames, start=1):

        try:
            if frame["participant_id"] != participant_id:
                ownership_valid = False

            if frame["session_id"] != session_id:
                ownership_valid = False

            if int(frame["frame_number"]) != index:
                timestamps_valid = False

            timestamp = float(frame["timestamp_seconds"])

            if not math.isfinite(timestamp):
                timestamps_valid = False

            if not (
                previous_timestamp < timestamp
                <= duration + TOLERANCE
            ):
                timestamps_valid = False

            if timestamp < 0:
                timestamps_valid = False

            previous_timestamp = timestamp

            valid_flag = frame["valid_measurement"]

            if valid_flag not in ("0", "1"):
                measurements_valid = False

            if valid_flag == "1":

                valid_count += 1

                right = float(frame["right_ear"])
                left = float(frame["left_ear"])
                average = float(frame["average_ear"])

                if int(frame["face_count"]) != 1:
                    measurements_valid = False

                if not all(
                    math.isfinite(value) and value >= 0
                    for value in (right, left, average)
                ):
                    measurements_valid = False

                if abs(average - (right + left) / 2) > TOLERANCE:
                    measurements_valid = False

        except (ValueError, KeyError, TypeError):
            measurements_valid = False

    coverage = (
        valid_count / len(frames) * 100
        if frames else 0.0
    )

    return {
        "valid_frames": valid_count,
        "coverage": coverage,
        "ownership_valid": ownership_valid,
        "timestamps_valid": timestamps_valid,
        "measurements_valid": measurements_valid
    }


def run_validation(participant_id, profile):

    paths = get_participant_paths(participant_id)

    participant_dir = Path(paths["participant_dir"]).resolve()
    profile_path = Path(paths["profile_path"]).resolve()

    if profile["calibration_status"] != "PROVISIONAL":
        raise ValueError(
            "Participant must have a provisional calibration."
        )

    if not profile["consent_confirmed"]:
        raise ValueError("Participant consent is required.")

    if profile["completed_sessions"] != 0:
        raise ValueError("Baseline sessions already exist.")

    calibration_reference = Path(profile["calibration_file"])

    if calibration_reference.is_absolute():
        raise ValueError("Invalid calibration path.")

    calibration_path = (
        PROJECT_ROOT / calibration_reference
    ).resolve()

    expected_calibration_dir = (
        participant_dir / "calibration"
    ).resolve()

    if calibration_path.parent != expected_calibration_dir:
        raise ValueError("Invalid calibration ownership path.")

    calibration = read_json(calibration_path)

    profile_hash_before = file_hash(profile_path)
    calibration_hash_before = file_hash(calibration_path)

    session_dir = get_latest_session(participant_dir)
    session_id = session_dir.name

    metadata_path = session_dir / "session_metadata.json"
    events_path = session_dir / "blink_events.csv"
    frames_path = session_dir / "synchronized_frames.csv"

    metadata = read_json(metadata_path)
    events = read_csv(events_path)
    frames = read_csv(frames_path)

    duration = float(metadata["duration_seconds"])

    if not math.isfinite(duration) or duration <= 0:
        raise ValueError("Invalid recording duration.")

    event_results = validate_events(events, duration)

    frame_results = validate_frames(
        frames,
        participant_id,
        session_id,
        duration
    )

    checks = {}

    checks["participant_ownership"] = (
        metadata["participant_id"] == participant_id
        and calibration["participant_id"] == participant_id
        and frame_results["ownership_valid"]
    )

    checks["session_identity"] = (
        metadata["session_id"] == session_id
    )

    checks["recording_completed"] = (
        metadata["recording_status"] == "COMPLETED"
        and metadata["stop_reason"] == "USER_FINISHED"
    )

    checks["protocol_confirmed"] = (
        metadata["protocol_completion_confirmed"] is True
    )

    checks["calibration_identity"] = (
        metadata["calibration_session_id"]
        == profile["calibration_session_id"]
        == calibration["session_id"]
        and metadata["calibration_file"]
        == calibration_path.name
    )

    checks["calibration_hash_match"] = (
        metadata["calibration_sha256"]
        == calibration_hash_before
    )

    checks["threshold_consistency"] = all(
        math.isclose(
            float(metadata[key]),
            float(calibration[key]),
            rel_tol=0,
            abs_tol=1e-8
        )
        and math.isclose(
            float(calibration[key]),
            float(profile["calibration_thresholds"][key]),
            rel_tol=0,
            abs_tol=1e-8
        )
        for key in ("open_threshold", "closed_threshold")
    )

    checks["threshold_order"] = (
        0 <= calibration["closed_threshold"]
        < calibration["open_threshold"]
    )

    checks["detector_configuration"] = (
        metadata["detector_version"] == "2.0"
        and metadata["measurement_method"] == "MediaPipe EAR"
        and metadata["max_frame_gap_seconds"] == 0.2
        and metadata["max_transition_seconds"] == 0.5
    )

    checks["event_count_consistency"] = (
        len(events) == metadata["complete_events"]
    )

    checks["frame_count_consistency"] = (
        len(frames) == metadata["total_frames"]
    )

    checks["valid_frame_count_consistency"] = (
        frame_results["valid_frames"]
        == metadata["valid_frames"]
    )

    checks["frame_coverage_consistency"] = math.isclose(
        frame_results["coverage"],
        float(metadata["frame_coverage_percent"]),
        abs_tol=0.01,
        rel_tol=0
    )

    checks["minimum_frame_coverage"] = (
        frame_results["coverage"] >= MINIMUM_COVERAGE
    )

    checks["frame_timestamps"] = (
        frame_results["timestamps_valid"]
    )

    checks["ear_measurement_consistency"] = (
        frame_results["measurements_valid"]
    )

    checks["event_timing_consistency"] = (
        event_results["timing_valid"]
    )

    checks["event_classification_consistency"] = (
        event_results["classification_valid"]
        and event_results["short_closures"]
        == metadata["short_closure_candidates"]
        and event_results["extended_closures"]
        == metadata["extended_closures"]
        and event_results["long_closures"]
        == metadata["long_closures"]
    )

    checks["profile_preserved"] = (
        metadata["profile_unchanged"] is True
        and file_hash(profile_path) == profile_hash_before
    )

    checks["calibration_preserved"] = (
        metadata["calibration_unchanged"] is True
        and file_hash(calibration_path) == calibration_hash_before
    )

    protocol_checks = {
        "expected_protocol_configuration": (
            metadata["expected_blinks"] == EXPECTED_BLINKS
            and metadata["expected_long_closures"]
            == EXPECTED_LONG_CLOSURES
        ),
        "expected_total_events": (
            len(events)
            == EXPECTED_BLINKS + EXPECTED_LONG_CLOSURES
        ),
        "expected_short_closures": (
            event_results["short_closures"] == EXPECTED_BLINKS
        ),
        "expected_extended_closures": (
            event_results["extended_closures"] == 0
        ),
        "expected_long_closures": (
            event_results["long_closures"]
            == EXPECTED_LONG_CLOSURES
        )
    }

    data_passed = all(checks.values())
    protocol_passed = all(protocol_checks.values())

    if not data_passed:
        status = "DATA_VALIDATION_FAILED"
    elif not protocol_passed:
        status = "THRESHOLD_ANALYSIS_REQUIRED"
    else:
        status = "PROVISIONAL_CONTROLLED_COUNT_MATCH"

    report = {
        "participant_id": participant_id,
        "session_id": session_id,
        "created_at": datetime.now().isoformat(),
        "validation_status": status,
        "data_checks": checks,
        "protocol_checks": protocol_checks,
        "data_validation_passed": data_passed,
        "protocol_count_match": protocol_passed,
        "event_results": event_results,
        "frame_results": frame_results,
        "expected_events": (
            EXPECTED_BLINKS + EXPECTED_LONG_CLOSURES
        ),
        "detected_events": len(events),
        "rejected_events": metadata["rejected_events"],
        "rejection_reasons": metadata["rejection_reasons"],
        "recovered_reopenings": metadata["recovered_reopenings"],
        "event_level_ground_truth_available": False,
        "clinical_validation": False,
        "baseline_eligible": False,
        "profile_updated": False
    }

    report_name = (
        "controlled_validation_report_"
        + datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        + ".json"
    )

    report_path = session_dir / report_name

    with report_path.open("x", encoding="utf-8") as file:
        json.dump(report, file, indent=4, allow_nan=False)

    print("\n" + "=" * 60)
    print("CONTROLLED CALIBRATION VALIDATION")
    print("=" * 60)

    print("Participant:", participant_id)
    print("Session:", session_id)

    print("\n--- AUTOMATED DATA CHECKS ---")

    for name, passed in checks.items():
        print(f"{name}: {'PASS' if passed else 'FAIL'}")

    print(
        f"\nData checks: "
        f"{sum(checks.values())}/{len(checks)} passed"
    )

    print("\n--- CONTROLLED PROTOCOL CHECKS ---")

    for name, passed in protocol_checks.items():
        print(f"{name}: {'PASS' if passed else 'FAIL'}")

    print(
        f"\nProtocol checks: "
        f"{sum(protocol_checks.values())}/"
        f"{len(protocol_checks)} passed"
    )

    print("\nExpected events:",
          EXPECTED_BLINKS + EXPECTED_LONG_CLOSURES)

    print("Detected events:", len(events))
    print("Short closures:", event_results["short_closures"])
    print("Extended closures:", event_results["extended_closures"])
    print("Long closures:", event_results["long_closures"])
    print("Frame coverage:", round(frame_results["coverage"], 2))
    print("Rejected events:", metadata["rejected_events"])

    print("\nValidation status:", status)
    print("Profile updated: False")
    print("Baseline eligible: False")
    print("Clinical validation: False")
    print("\nReport:", report_path)

    print("=" * 60)


def main():

    try:
        participant_id, profile = select_participant()

        run_validation(participant_id, profile)

    except (
        ValueError,
        OSError,
        KeyError,
        TypeError,
        RuntimeError
    ) as error:

        print("\nERROR:", error)
        raise SystemExit(1)

    except KeyboardInterrupt:
        print("\nValidation cancelled.")
        raise SystemExit(1)


if __name__ == "__main__":
    main()

#python -m py_compile .\src\66_participant_controlled_validation.py; if ($LASTEXITCODE -eq 0) { python .\src\66_participant_controlled_validation.py }