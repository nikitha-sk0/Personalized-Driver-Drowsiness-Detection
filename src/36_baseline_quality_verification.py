
import csv
import json
import math
import shutil
import statistics
import hashlib
from pathlib import Path
from datetime import datetime
from collections import Counter


# ==========================================================
# 1. PROJECT CONFIGURATION
# ==========================================================

PROJECT = Path(__file__).resolve().parents[1]

LOGS = PROJECT / "logs"
RESULTS = PROJECT / "results"
BASELINE = PROJECT / "baseline"

PARTICIPANT_ID = "P001"

PROFILE_FILE = (
    BASELINE / "profiles" / PARTICIPANT_ID / "profile.json"
)

SESSION_IDS = [
    "20261210_131243_139597",
    "20261210_132022_991905",
    "20261210_132946_325311"
]

CALIBRATION_ID = "20261209_155225_580646"

CALIBRATION_FILE = (
    "ear_calibration_20261209_155225_580646.json"
)

VALIDATION_SESSION = "20261210_130916_893530"

EXPECTED_CONFIGURATION = "higher"

OPEN_THRESHOLD = 0.20626509510912003
CLOSED_THRESHOLD = 0.1722364886663854

TARGET_DURATION = 300
MINIMUM_COVERAGE = 90.0

MAX_FRAME_GAP = 0.2
MAX_TRANSITION_TIME = 0.5

EXPECTED_BACKEND = "DSHOW"
EXPECTED_DETECTOR = "33_corrected_blink_detector"

TOLERANCE = 0.00001

RESULTS.mkdir(parents=True, exist_ok=True)


# ==========================================================
# 2. HELPER FUNCTIONS
# ==========================================================

def load_json(path):

    with open(path, "r", encoding="utf-8") as file:
        return json.load(file)


def load_csv(path):

    with open(path, "r", encoding="utf-8-sig",
              newline="") as file:

        return list(csv.DictReader(file))


def save_json(path, data):

    temporary_path = path.with_suffix(".tmp")

    with open(temporary_path, "w",
              encoding="utf-8") as file:

        json.dump(
            data,
            file,
            indent=4,
            allow_nan=False
        )

    temporary_path.replace(path)


def timestamp_now():

    return datetime.now().strftime(
        "%Y%m%d_%H%M%S_%f"
    )


def approximately_equal(a, b, tolerance=TOLERANCE):

    return math.isclose(
        float(a),
        float(b),
        rel_tol=0,
        abs_tol=tolerance
    )


def file_hash(path):

    digest = hashlib.sha256()

    with open(path, "rb") as file:

        for block in iter(
            lambda: file.read(65536), b""
        ):
            digest.update(block)

    return digest.hexdigest()


def add_check(checks, name, passed, details=""):

    checks.append({
        "check": name,
        "passed": bool(passed),
        "details": str(details)
    })

    status = "PASS" if passed else "FAIL"

    print(f"[{status}] {name}")

    if details:
        print(f"       {details}")


def is_valid_frame(row):

    if row["valid_measurement"] != "1":
        return False

    if int(row["face_count"]) != 1:
        return False

    try:

        return all(
            math.isfinite(float(row[key]))
            and float(row[key]) >= 0

            for key in [
                "right_ear",
                "left_ear",
                "average_ear"
            ]
        )

    except (ValueError, TypeError):
        return False


# ==========================================================
# 3. VERIFY INDIVIDUAL BASELINE SESSION
# ==========================================================

def verify_session(session_id, session_number):

    print("\n" + "=" * 65)

    print(f"VERIFYING BASELINE SESSION {session_number}")
    print(f"Session ID: {session_id}")

    print("=" * 65)

    checks = []
    warnings = []

    metadata_path = (
        LOGS / f"synchronized_session_{session_id}.json"
    )

    frame_path = (
        LOGS / f"synchronized_frames_{session_id}.csv"
    )

    event_path = (
        LOGS / f"blink_events_{session_id}.csv"
    )

    rejection_path = (
        LOGS / f"rejected_events_{session_id}.csv"
    )

    paths = [
        metadata_path,
        frame_path,
        event_path,
        rejection_path
    ]

    files_exist = all(path.is_file() for path in paths)

    add_check(
        checks,
        "All four recording files exist",
        files_exist
    )

    if not files_exist:

        return {
            "session_id": session_id,
            "passed": False,
            "checks": checks
        }

    metadata = load_json(metadata_path)
    frames = load_csv(frame_path)
    events = load_csv(event_path)
    rejections = load_csv(rejection_path)

    # ------------------------------------------------------
    # Metadata verification
    # ------------------------------------------------------

    add_check(
        checks,
        "Session identity",
        metadata["session_id"] == session_id
    )

    add_check(
        checks,
        "Correct participant",
        metadata["participant_id"] == PARTICIPANT_ID
    )

    add_check(
        checks,
        "Correct calibration",
        metadata["calibration_session_id"] == CALIBRATION_ID
        and metadata["calibration_file"] == CALIBRATION_FILE
    )

    add_check(
        checks,
        "Correct detector configuration",
        metadata["configuration"] == EXPECTED_CONFIGURATION
        and metadata["detector_version"] == EXPECTED_DETECTOR
    )

    add_check(
        checks,
        "Correct recording type",
        metadata["recording_type"] == "EXPERIMENTAL_VALIDATION"
        and metadata["baseline_accepted"] is False
    )

    add_check(
        checks,
        "Correct EAR thresholds",
        approximately_equal(
            metadata["open_threshold"], OPEN_THRESHOLD
        )
        and approximately_equal(
            metadata["closed_threshold"], CLOSED_THRESHOLD
        )
    )

    add_check(
        checks,
        "Correct transition and frame-gap limits",
        approximately_equal(
            metadata["max_transition_seconds"],
            MAX_TRANSITION_TIME
        )
        and approximately_equal(
            metadata["max_frame_gap_seconds"],
            MAX_FRAME_GAP
        )
    )

    add_check(
        checks,
        "Correct camera backend",
        metadata["camera_backend"] == EXPECTED_BACKEND
        and metadata["camera_resolution"] == [640, 480]
    )

    add_check(
        checks,
        "Correct recording duration",
        metadata["target_duration_seconds"] == TARGET_DURATION
        and TARGET_DURATION
        <= metadata["duration_seconds"]
        <= TARGET_DURATION + 2
    )

    add_check(
        checks,
        "Automatic recording completion",
        metadata["stop_reason"] == "TARGET_DURATION_REACHED"
    )

    add_check(
        checks,
        "Original calibration preserved",
        metadata["calibration_modified"] is False
    )

    add_check(
        checks,
        "Metadata file references",
        metadata["frame_file"] == frame_path.name
        and metadata["event_file"] == event_path.name
        and metadata["rejection_file"] == rejection_path.name
    )

    # ------------------------------------------------------
    # Frame verification
    # ------------------------------------------------------

    total_frames = len(frames)

    valid_frames = sum(
        is_valid_frame(row) for row in frames
    )

    add_check(
        checks,
        "Frame count matches metadata",
        total_frames > 1
        and total_frames == metadata["total_frames"],
        total_frames
    )

    add_check(
        checks,
        "Valid frame count matches metadata",
        valid_frames == metadata["valid_frames"],
        valid_frames
    )

    if total_frames < 2:

        return {
            "session_id": session_id,
            "passed": False,
            "checks": checks
        }

    frame_numbers = [
        int(row["frame_number"]) for row in frames
    ]

    timestamps = [
        float(row["timestamp_seconds"]) for row in frames
    ]

    add_check(
        checks,
        "Frame session IDs are consistent",
        all(
            row["session_id"] == session_id
            for row in frames
        )
    )

    add_check(
        checks,
        "Frame numbers are consecutive",
        frame_numbers == list(
            range(
                frame_numbers[0],
                frame_numbers[0] + total_frames
            )
        )
    )

    add_check(
        checks,
        "Frame timestamps are finite and increasing",
        all(math.isfinite(t) for t in timestamps)
        and all(
            timestamps[i] > timestamps[i - 1]
            for i in range(1, total_frames)
        )
        and timestamps[0] >= 0
        and timestamps[-1] <= TARGET_DURATION + TOLERANCE
    )

    valid_observation_time = 0.0
    large_frame_gaps = 0

    for i in range(1, total_frames):

        gap = timestamps[i] - timestamps[i - 1]

        if gap > MAX_FRAME_GAP:

            large_frame_gaps += 1
            continue

        if (
            gap > 0
            and is_valid_frame(frames[i - 1])
            and is_valid_frame(frames[i])
        ):

            valid_observation_time += gap

    time_coverage = (
        valid_observation_time / TARGET_DURATION
    ) * 100

    add_check(
        checks,
        "Minimum valid time coverage",
        time_coverage >= MINIMUM_COVERAGE,
        f"{time_coverage:.4f}%"
    )

    add_check(
        checks,
        "Recalculated coverage matches metadata",
        approximately_equal(
            time_coverage,
            metadata["time_coverage_percent"],
            tolerance=0.01
        )
    )

    add_check(
        checks,
        "Large frame gap count matches metadata",
        large_frame_gaps == metadata["large_frame_gaps"],
        large_frame_gaps
    )

    duplicate_frames = sum(
        str(row["duplicate_image"]).strip().lower()
        in {"1", "true"}

        for row in frames
    )

    add_check(
        checks,
        "Duplicate image count matches metadata",
        duplicate_frames == metadata["duplicate_image_pairs"],
        duplicate_frames
    )

    # Strict requirement for these selected recordings.

    add_check(
        checks,
        "No duplicate consecutive images",
        duplicate_frames == 0
    )

    # ------------------------------------------------------
    # Event verification
    # ------------------------------------------------------

    add_check(
        checks,
        "Event count matches metadata",
        len(events) == metadata["complete_events"],
        len(events)
    )

    event_ids = []
    invalid_events = []
    short_events = 0
    extended_events = 0
    prolonged_events = 0

    previous_end = -1.0

    median_frame_interval = statistics.median(
        timestamps[i] - timestamps[i - 1]
        for i in range(1, total_frames)
    )

    subframe_closed_durations = 0

    for event in events:

        event_id = int(event["event_id"])

        event_ids.append(event_id)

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

        valid = (
            all(math.isfinite(v) for v in values)
            and timestamps[0] - TOLERANCE <= t1
            and t1 <= t2 <= t3 <= t4
            and t4 <= timestamps[-1] + TOLERANCE
            and t1 >= previous_end - TOLERANCE
            and closing >= 0
            and closed >= 0
            and reopening >= 0
            and duration > 0
            and approximately_equal(closing, t2 - t1)
            and approximately_equal(closed, t3 - t2)
            and approximately_equal(reopening, t4 - t3)
            and approximately_equal(duration, t4 - t1)
            and approximately_equal(
                duration,
                closing + closed + reopening
            )
            and closing <= MAX_TRANSITION_TIME + TOLERANCE
            and reopening <= MAX_TRANSITION_TIME + TOLERANCE
        )

        if not valid:
            invalid_events.append(event_id)

        previous_end = t4

        if closed < 0.5:

            short_events += 1

        elif closed < 1.0:

            extended_events += 1

        else:

            prolonged_events += 1

        if closed < median_frame_interval:

            subframe_closed_durations += 1

    add_check(
        checks,
        "Event IDs are unique and consecutive",
        event_ids == list(range(1, len(events) + 1))
    )

    add_check(
        checks,
        "Event timing and duration consistency",
        len(invalid_events) == 0,
        f"Invalid events: {invalid_events}"
    )

    add_check(
        checks,
        "Closure classifications match metadata",
        short_events == metadata["short_closure_candidates"]
        and extended_events == metadata["extended_closures"]
        and prolonged_events == metadata["prolonged_closures"]
    )

    add_check(
        checks,
        "Sufficient blink candidates for feature extraction",
        short_events >= 2,
        short_events
    )

    # ------------------------------------------------------
    # Rejection verification
    # ------------------------------------------------------

    rejection_counts = Counter()

    for row in rejections:

        rejection_counts[row["reason"]] += int(row["count"])

    rejected_events = sum(rejection_counts.values())

    add_check(
        checks,
        "Rejected event count matches metadata",
        rejected_events == metadata["rejected_events"],
        rejected_events
    )

    add_check(
        checks,
        "Rejection reasons match metadata",
        dict(rejection_counts) == metadata["rejection_reasons"]
    )

    total_attempts = len(events) + rejected_events

    rejection_rate = (
        rejected_events / total_attempts * 100
        if total_attempts else 0
    )

    # ------------------------------------------------------
    # Measurement limitations and review flags
    # ------------------------------------------------------

    if subframe_closed_durations > 0:

        warnings.append(
            f"{subframe_closed_durations} closed-eye durations "
            "are shorter than the median frame interval. "
            "These are interpolated estimates."
        )

    if extended_events > 0 or prolonged_events > 0:

        warnings.append(
            "Extended or prolonged closures require review."
        )

    if large_frame_gaps > 0:

        warnings.append(
            "Large frame gaps were present."
        )

    if rejection_rate > 20:

        warnings.append(
            "Event rejection rate exceeds the provisional "
            "20 percent review threshold."
        )

    passed = all(
        check["passed"] for check in checks
    )

    print("\n--- SESSION SUMMARY ---")

    print(f"Valid frames: {valid_frames}/{total_frames}")
    print(f"Time coverage: {time_coverage:.4f}%")
    print(f"Blink candidates: {short_events}")
    print(f"Extended closures: {extended_events}")
    print(f"Prolonged closures: {prolonged_events}")
    print(f"Rejected events: {rejected_events}")
    print(f"Rejection rate: {rejection_rate:.2f}%")

    print(
        "Technical verification:",
        "PASS" if passed else "FAIL"
    )

    for warning in warnings:

        print("REVIEW:", warning)

    return {
        "session_number": session_number,
        "session_id": session_id,
        "participant_id": PARTICIPANT_ID,
        "passed": passed,
        "total_frames": total_frames,
        "valid_frames": valid_frames,
        "valid_observation_seconds": valid_observation_time,
        "time_coverage_percent": time_coverage,
        "blink_candidates": short_events,
        "extended_closures": extended_events,
        "prolonged_closures": prolonged_events,
        "rejected_events": rejected_events,
        "rejection_percent": rejection_rate,
        "duplicate_frames": duplicate_frames,
        "large_frame_gaps": large_frame_gaps,
        "median_frame_interval_seconds": median_frame_interval,
        "subframe_closed_durations": subframe_closed_durations,
        "checks": checks,
        "warnings": warnings,
        "source_file_hashes": {
            path.name: file_hash(path)
            for path in paths
        }
    }


# ==========================================================
# 4. VERIFY PARTICIPANT PROFILE
# ==========================================================

def verify_profile(profile):

    if profile["participant_id"] != PARTICIPANT_ID:
        raise ValueError("Incorrect participant profile.")

    if not profile["consent_confirmed"]:
        raise ValueError("Participant consent not confirmed.")

    if profile["calibration_session_id"] != CALIBRATION_ID:
        raise ValueError("Calibration session mismatch.")

    if profile["calibration_status"] != "CONTROLLED_TEST_PASSED":
        raise ValueError("Original calibration check incomplete.")

    if profile["required_sessions"] != len(SESSION_IDS):
        raise ValueError("Required session count mismatch.")

    if profile["session_duration_seconds"] != TARGET_DURATION:
        raise ValueError("Baseline duration mismatch.")

    if profile["minimum_time_coverage_percent"] != MINIMUM_COVERAGE:
        raise ValueError("Minimum coverage mismatch.")

    if profile["completed_sessions"] != 0:
        raise ValueError(
            "Profile already contains accepted sessions. "
            "Stopping to prevent duplicate acceptance."
        )

    if profile["session_ids"]:
        raise ValueError("Existing session IDs found.")

    if profile.get("baseline_file") is not None:
        raise ValueError("Existing baseline found.")

    if len(set(SESSION_IDS)) != len(SESSION_IDS):
        raise ValueError("Duplicate candidate session IDs.")

    calibration_path = BASELINE / CALIBRATION_FILE

    calibration = load_json(calibration_path)

    if calibration["session_id"] != CALIBRATION_ID:
        raise ValueError("Calibration file identity mismatch.")

    open_median = float(calibration["open_ear_median"])
    closed_median = float(calibration["closed_ear_median"])

    ear_range = open_median - closed_median

    calculated_open = closed_median + 0.65 * ear_range
    calculated_closed = closed_median + 0.50 * ear_range

    if not (
        approximately_equal(calculated_open, OPEN_THRESHOLD)
        and approximately_equal(calculated_closed, CLOSED_THRESHOLD)
    ):

        raise ValueError(
            "Selected thresholds do not match calibration."
        )

    print("[PASS] Participant profile verified.")

    return calibration_path


# ==========================================================
# 5. MAIN VERIFICATION
# ==========================================================

def main():

    print("=" * 65)
    print("PERSONALIZED BASELINE QUALITY VERIFICATION")
    print("=" * 65)

    print(f"Participant: {PARTICIPANT_ID}")
    print(f"Required sessions: {len(SESSION_IDS)}")
    print("Configuration: Higher")
    print("Webcam required: No")

    profile = load_json(PROFILE_FILE)

    calibration_path = verify_profile(profile)

    calibration_hash = file_hash(calibration_path)

    session_reports = []

    for number, session_id in enumerate(
        SESSION_IDS, start=1
    ):

        try:

            result = verify_session(
                session_id,
                number
            )

        except Exception as error:

            result = {
                "session_number": number,
                "session_id": session_id,
                "passed": False,
                "error": str(error)
            }

            print(f"[FAIL] Verification error: {error}")

        session_reports.append(result)

    all_passed = all(
        result["passed"]
        for result in session_reports
    )

    report_path = (
        RESULTS
        / f"baseline_quality_{PARTICIPANT_ID}_{timestamp_now()}.json"
    )

    report = {
        "participant_id": PARTICIPANT_ID,
        "calibration_session_id": CALIBRATION_ID,
        "configuration": EXPECTED_CONFIGURATION,
        "session_ids": SESSION_IDS,
        "all_technical_checks_passed": all_passed,
        "protocol_confirmed": False,
        "baseline_sessions_accepted": False,
        "baseline_generated": False,
        "clinical_validation": False,
        "event_level_ground_truth_available": False,
        "original_calibration_sha256": calibration_hash,
        "session_reports": session_reports
    }

    save_json(report_path, report)

    print("\n" + "=" * 65)
    print("FINAL VERIFICATION SUMMARY")
    print("=" * 65)

    for result in session_reports:

        status = "PASS" if result["passed"] else "FAIL"

        print(
            f"{result['session_id']}: {status}"
        )

    print(f"\nVerification report: {report_path}")

    if not all_passed:

        print("\nOne or more sessions failed verification.")
        print("Participant profile was not modified.")

        return

    print("\nAll three sessions passed technical verification.")

    print("\nConfirm that P001 was alert, looking towards")
    print("the laptop and blinking naturally during all")
    print("three recordings.")

    print("\nReview any measurement warnings shown above.")
    print("Acceptance is for a provisional software baseline.")

    confirmation = input(
        "\nType ACCEPT to confirm and accept all three sessions: "
    ).strip().upper()

    if confirmation != "ACCEPT":

        print("Acceptance cancelled.")
        print("Participant profile was not modified.")

        return

    # Ensure original files have not changed since verification.

    if file_hash(calibration_path) != calibration_hash:

        raise RuntimeError(
            "Calibration changed during verification."
        )

    for result in session_reports:

        for filename, expected_hash in (
            result["source_file_hashes"].items()
        ):

            if file_hash(LOGS / filename) != expected_hash:

                raise RuntimeError(
                    f"Source file changed: {filename}"
                )

    if load_json(PROFILE_FILE) != profile:

        raise RuntimeError(
            "Participant profile changed during verification."
        )

    # ------------------------------------------------------
    # Back up the original participant profile
    # ------------------------------------------------------

    backup_path = (
        PROFILE_FILE.parent
        / f"profile_backup_{timestamp_now()}.json"
    )

    shutil.copy2(PROFILE_FILE, backup_path)

    # ------------------------------------------------------
    # Accept the baseline sessions
    # ------------------------------------------------------

    profile["completed_sessions"] = len(SESSION_IDS)
    profile["session_ids"] = SESSION_IDS.copy()

    profile["baseline_status"] = "SESSIONS_VERIFIED"

    profile["baseline_quality_report"] = str(
        report_path.relative_to(PROJECT)
    )

    profile["baseline_sessions_verified_at"] = (
        datetime.now().isoformat()
    )

    profile["baseline_recording_protocol_confirmed"] = True

    profile["baseline_configuration"] = {
        "configuration": EXPECTED_CONFIGURATION,
        "open_threshold": OPEN_THRESHOLD,
        "closed_threshold": CLOSED_THRESHOLD,
        "max_transition_seconds": MAX_TRANSITION_TIME,
        "max_frame_gap_seconds": MAX_FRAME_GAP,
        "camera_backend": EXPECTED_BACKEND,
        "camera_resolution": [640, 480],
        "detector_version": EXPECTED_DETECTOR,
        "measurement_method": "MediaPipe EAR",
        "validation_session_id": VALIDATION_SESSION,
        "validation_status": "PROVISIONAL_CONTROLLED_COUNT_MATCH"
    }

    profile["baseline_file"] = None
    profile["clinical_validation"] = False

    report["protocol_confirmed"] = True
    report["acceptance_requested"] = True

    save_json(report_path, report)

    save_json(PROFILE_FILE, profile)

    report["baseline_sessions_accepted"] = True

    report["profile_backup"] = str(
        backup_path.relative_to(PROJECT)
    )

    save_json(report_path, report)

    print("\n" + "=" * 65)
    print("BASELINE SESSION ACCEPTANCE COMPLETED")
    print("=" * 65)

    print(f"Participant: {PARTICIPANT_ID}")
    print("Required sessions: 3")
    print("Accepted sessions: 3")
    print("Baseline status: SESSIONS_VERIFIED")

    print(
        "Total valid frames:",
        sum(
            result["valid_frames"]
            for result in session_reports
        )
    )

    print(
        "Total blink candidates:",
        sum(
            result["blink_candidates"]
            for result in session_reports
        )
    )

    print("Original calibration modified: No")
    print("Original recording files modified: No")
    print("Personalized baseline generated: No")

    print(f"\nProfile updated: {PROFILE_FILE}")
    print(f"Profile backup: {backup_path}")
    print(f"Quality report: {report_path}")

    print("\nNEXT STEP: Personalized baseline generation.")


if __name__ == "__main__":

    main()

#python -m py_compile src/36_baseline_quality_verification.py
#python src/36_baseline_quality_verification.py