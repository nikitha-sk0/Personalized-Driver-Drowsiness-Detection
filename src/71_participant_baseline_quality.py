
import csv
import json
import math
import hashlib
import importlib
import os
import tempfile

from pathlib import Path
from datetime import datetime
from collections import Counter
from statistics import median

PROJECT = Path(__file__).resolve().parent.parent

recording_module = importlib.import_module(
    "70_participant_baseline_recording"
)

TOLERANCE = 0.00001
REJECTION_REVIEW_THRESHOLD = 20.0


def timestamp_now():

    return datetime.now().strftime(
        "%Y%m%d_%H%M%S_%f"
    )


def read_json(path):

    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def read_csv(path):

    with path.open(
        "r", encoding="utf-8-sig", newline=""
    ) as file:

        return list(csv.DictReader(file))


def file_hash(path):

    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest()


def approximately_equal(a, b, tolerance=TOLERANCE):

    return math.isclose(
        float(a),
        float(b),
        rel_tol=0,
        abs_tol=tolerance
    )


def save_json(path, data):

    with path.open("x", encoding="utf-8") as file:

        json.dump(
            data,
            file,
            indent=4,
            allow_nan=False
        )


def valid_frame(row):

    if (
        row["valid_measurement"] != "1"
        or int(row["face_count"]) != 1
        or row["duplicate_image"] != "0"
    ):
        return False

    try:

        right = float(row["right_ear"])
        left = float(row["left_ear"])
        average = float(row["average_ear"])

        return (
            all(
                math.isfinite(value) and value >= 0
                for value in (right, left, average)
            )
            and approximately_equal(
                average,
                (right + left) / 2
            )
        )

    except (ValueError, TypeError):

        return False


def verify_session(context, session_id, session_number):

    session_dir = (
        context["sessions_dir"] / session_id
    )

    metadata_path = session_dir / "session_metadata.json"
    frame_path = session_dir / "synchronized_frames.csv"
    event_path = session_dir / "blink_events.csv"
    rejection_path = session_dir / "rejected_events.csv"

    paths = [
        metadata_path,
        frame_path,
        event_path,
        rejection_path
    ]

    checks = {}
    warnings = []

    def check(name, passed):

        checks[name] = bool(passed)

    check(
        "recording_files_exist",
        all(
            path.is_file()
            and not path.is_symlink()
            and path.resolve().parent == session_dir
            for path in paths
        )
    )

    if not checks["recording_files_exist"]:

        raise ValueError("Missing or invalid recording files.")

    source_hashes = {
        path.name: file_hash(path)
        for path in paths
    }

    metadata = read_json(metadata_path)
    frames = read_csv(frame_path)
    events = read_csv(event_path)
    rejections = read_csv(rejection_path)

    duration = context["duration"]
    minimum_coverage = context["minimum_coverage"]
    max_gap = context["max_gap"]
    timeout = context["timeout"]

    # ==========================================
    # 1. METADATA VERIFICATION
    # ==========================================

    check(
        "session_identity",
        metadata["session_id"] == session_id
        and metadata["baseline_session_number"]
        == session_number
    )

    check(
        "participant_identity",
        metadata["participant_id"]
        == context["participant_id"]
    )

    check(
        "calibration_identity",
        metadata["calibration_session_id"]
        == context["calibration_id"]
        and (
            PROJECT / metadata["calibration_file"]
        ).resolve() == context["calibration_path"]
    )

    check(
        "calibration_integrity",
        metadata["calibration_sha256"]
        == file_hash(context["calibration_path"])
    )

    check(
        "detector_configuration",
        metadata["configuration"]
        == context["configuration"]
        and metadata["detector_version"] == "2.0"
        and metadata["detector_source"]
        == "50_refined_blink_detector"
        and metadata["measurement_method"]
        == "MediaPipe EAR"
    )

    check(
        "recording_type",
        metadata["recording_type"]
        == "PERSONALIZED_BASELINE"
        and metadata["baseline_accepted"] is False
    )

    check(
        "personalized_thresholds",
        approximately_equal(
            metadata["open_threshold"],
            context["open_threshold"]
        )
        and approximately_equal(
            metadata["closed_threshold"],
            context["closed_threshold"]
        )
    )

    check(
        "transition_and_gap_limits",
        approximately_equal(
            metadata["max_transition_seconds"],
            timeout
        )
        and approximately_equal(
            metadata["max_frame_gap_seconds"],
            max_gap
        )
    )

    check(
        "camera_configuration",
        metadata["camera_backend"] == "DSHOW"
        and metadata["camera_resolution"] == [640, 480]
    )

    check(
        "recording_duration",
        metadata["target_duration_seconds"] == duration
        and duration
        <= metadata["duration_seconds"]
        <= duration + 2
    )

    check(
        "automatic_completion",
        metadata["recording_status"] == "COMPLETED"
        and metadata["stop_reason"]
        == "TARGET_DURATION_REACHED"
        and metadata["recording_error"] is None
    )

    check(
        "preliminary_quality",
        metadata["preliminary_quality_passed"] is True
        and len(metadata["preliminary_quality_checks"]) == 9
        and all(
            value is True
            for value in
            metadata["preliminary_quality_checks"].values()
        )
    )

    check(
        "original_data_preserved",
        metadata["protected_files_unchanged"] is True
        and metadata["profile_updated"] is False
    )

    check(
        "metadata_file_references",
        metadata["frame_file"] == frame_path.name
        and metadata["event_file"] == event_path.name
        and metadata["rejection_file"] == rejection_path.name
    )

    # ==========================================
    # 2. FRAME VERIFICATION
    # ==========================================

    total_frames = len(frames)

    if total_frames < 2:

        raise ValueError("Insufficient frame data.")

    validity = [
        valid_frame(row)
        for row in frames
    ]

    valid_frames = sum(validity)

    frame_numbers = [
        int(row["frame_number"])
        for row in frames
    ]

    timestamps = [
        float(row["timestamp_seconds"])
        for row in frames
    ]

    check(
        "frame_count",
        total_frames == metadata["total_frames"]
    )

    check(
        "valid_frame_count",
        valid_frames == metadata["valid_frames"]
    )

    check(
        "frame_session_identity",
        all(
            row["session_id"] == session_id
            for row in frames
        )
    )

    check(
        "consecutive_frame_numbers",
        frame_numbers
        == list(range(1, total_frames + 1))
    )

    check(
        "valid_frame_measurements",
        all(
            row["valid_measurement"] in ("0", "1")
            and row["duplicate_image"] in ("0", "1")
            and (
                row["valid_measurement"] != "1"
                or valid
            )
            for row, valid in zip(frames, validity)
        )
    )

    timestamps_valid = (
        all(math.isfinite(t) for t in timestamps)
        and timestamps[0] >= 0
        and timestamps[-1] <= duration + TOLERANCE
        and all(
            timestamps[i] > timestamps[i - 1]
            for i in range(1, total_frames)
        )
    )

    check(
        "frame_timestamps",
        timestamps_valid
    )

    if not timestamps_valid:

        raise ValueError("Invalid frame timestamps.")

    valid_observation_time = 0.0
    large_frame_gaps = 0

    intervals = []

    for i in range(1, total_frames):

        gap = timestamps[i] - timestamps[i - 1]

        intervals.append(gap)

        if gap > max_gap:

            large_frame_gaps += 1

        elif validity[i - 1] and validity[i]:

            valid_observation_time += gap

    time_coverage = (
        valid_observation_time / duration * 100
    )

    frame_coverage = (
        valid_frames / total_frames * 100
    )

    check(
        "minimum_time_coverage",
        time_coverage >= minimum_coverage
    )

    check(
        "minimum_frame_coverage",
        frame_coverage >= minimum_coverage
    )

    check(
        "coverage_consistency",
        approximately_equal(
            time_coverage,
            metadata["time_coverage_percent"],
            0.01
        )
        and approximately_equal(
            frame_coverage,
            metadata["frame_coverage_percent"],
            0.01
        )
        and approximately_equal(
            valid_observation_time,
            metadata["valid_observation_seconds"],
            0.03
        )
    )

    check(
        "large_frame_gap_consistency",
        large_frame_gaps
        == metadata["large_frame_gaps"]
    )

    duplicate_frames = sum(
        row["duplicate_image"] == "1"
        for row in frames
    )

    check(
        "duplicate_count_consistency",
        duplicate_frames
        == metadata["duplicate_image_pairs"]
    )

    check(
        "no_duplicate_images",
        duplicate_frames == 0
    )

    # ==========================================
    # 3. EVENT VERIFICATION
    # ==========================================

    check(
        "event_count",
        len(events) == metadata["complete_events"]
    )

    event_ids = []
    invalid_events = []

    short_events = 0
    extended_events = 0
    prolonged_events = 0

    previous_end = -1.0

    median_frame_interval = median(intervals)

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
        blink_duration = float(event["blink_duration"])

        values = [
            t1, t2, t3, t4,
            closing, closed,
            reopening, blink_duration
        ]

        event_valid = (
            all(math.isfinite(v) for v in values)
            and timestamps[0] - TOLERANCE <= t1
            and t1 <= t2 <= t3 <= t4
            and t4 <= timestamps[-1] + TOLERANCE
            and t1 >= previous_end - TOLERANCE
            and closing >= 0
            and closed >= 0
            and reopening >= 0
            and blink_duration > 0
            and approximately_equal(closing, t2 - t1)
            and approximately_equal(closed, t3 - t2)
            and approximately_equal(reopening, t4 - t3)
            and approximately_equal(blink_duration, t4 - t1)
            and approximately_equal(
                blink_duration,
                closing + closed + reopening
            )
            and closing <= timeout + TOLERANCE
            and reopening <= timeout + TOLERANCE
        )

        if not event_valid:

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

    check(
        "consecutive_event_ids",
        event_ids
        == list(range(1, len(events) + 1))
    )

    check(
        "event_timing_consistency",
        len(invalid_events) == 0
    )

    check(
        "closure_classification_consistency",
        short_events == metadata["short_closure_candidates"]
        and extended_events == metadata["extended_closures"]
        and prolonged_events == metadata["prolonged_closures"]
    )

    check(
        "sufficient_blink_candidates",
        short_events >= 2
    )

    frame_event_ids = [
        int(row["event_id"])
        for row in frames
        if row["event_id"].strip()
    ]

    check(
        "frame_event_synchronization",
        frame_event_ids == event_ids
    )

    # ==========================================
    # 4. REJECTION VERIFICATION
    # ==========================================

    rejection_counts = Counter()

    rejection_rows_valid = True

    for row in rejections:

        count = int(row["count"])
        frame_number = int(row["frame_number"])
        timestamp = float(row["timestamp_seconds"])

        if not (
            count > 0
            and row["reason"].strip()
            and 1 <= frame_number <= total_frames
            and math.isfinite(timestamp)
            and 0 <= timestamp
            <= metadata["duration_seconds"] + TOLERANCE
        ):

            rejection_rows_valid = False

        rejection_counts[row["reason"]] += count

    rejected_events = sum(
        rejection_counts.values()
    )

    check(
        "rejection_rows_valid",
        rejection_rows_valid
    )

    check(
        "rejection_count_consistency",
        rejected_events == metadata["rejected_events"]
    )

    check(
        "rejection_reason_consistency",
        dict(rejection_counts)
        == metadata["rejection_reasons"]
    )

    total_attempts = len(events) + rejected_events

    rejection_rate = (
        rejected_events / total_attempts * 100
        if total_attempts else 0
    )

    check(
        "rejection_rate_consistency",
        approximately_equal(
            rejection_rate,
            metadata["rejection_percent"],
            0.01
        )
    )

    # ==========================================
    # 5. MEASUREMENT REVIEW WARNINGS
    # ==========================================

    if subframe_closed_durations > 0:

        warnings.append(
            f"{subframe_closed_durations} closed-eye "
            "durations are shorter than the median "
            "frame interval. These are interpolated estimates."
        )

    if extended_events or prolonged_events:

        warnings.append(
            "Extended or prolonged closures require review."
        )

    if large_frame_gaps:

        warnings.append(
            f"{large_frame_gaps} large frame gaps detected."
        )

    if rejection_rate > REJECTION_REVIEW_THRESHOLD:

        warnings.append(
            f"Rejection rate {rejection_rate:.2f}% "
            "exceeds the existing 20% review threshold."
        )

    check(
        "source_files_preserved",
        all(
            file_hash(path) == source_hashes[path.name]
            for path in paths
        )
    )

    passed = all(checks.values())

    result = {
        "participant_id": context["participant_id"],
        "session_id": session_id,
        "session_number": session_number,
        "passed": passed,
        "checks": checks,
        "checks_passed": sum(checks.values()),
        "total_checks": len(checks),
        "duration_seconds": metadata["duration_seconds"],
        "total_frames": total_frames,
        "valid_frames": valid_frames,
        "frame_coverage_percent": frame_coverage,
        "valid_observation_seconds": valid_observation_time,
        "time_coverage_percent": time_coverage,
        "complete_events": len(events),
        "blink_candidates": short_events,
        "extended_closures": extended_events,
        "prolonged_closures": prolonged_events,
        "rejected_events": rejected_events,
        "rejection_percent": rejection_rate,
        "rejection_reasons": dict(rejection_counts),
        "recovered_reopenings": metadata["recovered_reopenings"],
        "duplicate_frames": duplicate_frames,
        "large_frame_gaps": large_frame_gaps,
        "median_frame_interval_seconds": median_frame_interval,
        "subframe_closed_durations": subframe_closed_durations,
        "invalid_events": invalid_events,
        "warnings": warnings,
        "source_file_hashes": source_hashes
    }

    print(f"\n===== SESSION {session_number} =====")

    print("Session ID:", session_id)

    print(
        "Technical checks:",
        f"{sum(checks.values())}/{len(checks)}"
    )

    print("Technical verification:", "PASS" if passed else "FAIL")

    print("Valid frames:", f"{valid_frames}/{total_frames}")
    print("Time coverage:", round(time_coverage, 4))
    print("Complete events:", len(events))
    print("Short closure candidates:", short_events)
    print("Extended closures:", extended_events)
    print("Prolonged closures:", prolonged_events)
    print("Rejected candidates:", rejected_events)
    print("Rejection rate:", round(rejection_rate, 2))
    print("Rejection reasons:", dict(rejection_counts))
    print("Recovered reopenings:", metadata["recovered_reopenings"])

    for name, status in checks.items():

        if not status:

            print("FAILED CHECK:", name)

    if invalid_events:

        print("Invalid event IDs:", invalid_events)

    for warning in warnings:

        print("REVIEW:", warning)

    return result


def verify_source_integrity(context, session_reports):

    if not recording_module.protected_files_unchanged(context):

        raise RuntimeError("Protected participant files changed.")

    for result in session_reports:

        session_dir = (
            context["sessions_dir"]
            / result["session_id"]
        )

        for filename, expected_hash in (
            result["source_file_hashes"].items()
        ):

            if file_hash(session_dir / filename) != expected_hash:

                raise RuntimeError(
                    f"Recording source changed: {filename}"
                )


def update_profile(profile_path, original_bytes, updated):

    if profile_path.read_bytes() != original_bytes:

        raise RuntimeError("Profile changed during verification.")

    backup_path = (
        profile_path.parent
        / f"profile_backup_{timestamp_now()}.json"
    )

    with backup_path.open("xb") as file:

        file.write(original_bytes)
        file.flush()
        os.fsync(file.fileno())

    temporary_path = None

    try:

        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=profile_path.parent,
            prefix="profile_",
            suffix=".tmp",
            delete=False
        ) as file:

            temporary_path = Path(file.name)

            json.dump(
                updated,
                file,
                indent=4,
                allow_nan=False
            )

            file.flush()
            os.fsync(file.fileno())

        if profile_path.read_bytes() != original_bytes:

            raise RuntimeError("Profile changed before acceptance.")

        os.replace(
            temporary_path,
            profile_path
        )

    finally:

        if (
            temporary_path is not None
            and temporary_path.exists()
        ):

            temporary_path.unlink()

    if read_json(profile_path) != updated:

        raise RuntimeError("Updated profile verification failed.")

    if backup_path.read_bytes() != original_bytes:

        raise RuntimeError("Profile backup verification failed.")

    return backup_path


def main():

    context = recording_module.prepare_participant()

    profile = context["profile"]

    participant_id = context["participant_id"]

    profile_path = (
        context["participant_dir"] / "profile.json"
    )

    original_profile_bytes = profile_path.read_bytes()

    if (
        profile["completed_sessions"] != 0
        or profile["session_ids"]
        or profile["baseline_file"] is not None
        or profile["baseline_status"] != "PENDING"
    ):

        raise ValueError("Baseline sessions already accepted.")

    candidates, excluded = (
        recording_module.inspect_sessions(context)
    )

    required = context["required_sessions"]

    print("\n===== BASELINE QUALITY VERIFICATION =====")

    print("Participant:", participant_id)
    print("Required sessions:", required)
    print("Recording candidates:", len(candidates))
    print("Excluded recordings:", len(excluded))
    print("Webcam required: False")

    if len(candidates) != required:

        raise ValueError(
            "Expected exactly the required number "
            "of completed recording candidates."
        )

    for session_id in excluded:

        print("Excluded session:", session_id)

    session_reports = []

    for number, session_id in enumerate(
        candidates, start=1
    ):

        try:

            result = verify_session(
                context,
                session_id,
                number
            )

        except Exception as error:

            result = {
                "session_id": session_id,
                "session_number": number,
                "passed": False,
                "error": str(error)
            }

            print(
                f"Session {number} verification failed:",
                error
            )

        session_reports.append(result)

    all_passed = all(
        result["passed"]
        for result in session_reports
    )

    report_dir = (
        context["participant_dir"] / "quality_reports"
    )

    if report_dir.resolve() != report_dir:

        raise ValueError("Invalid quality report directory.")

    report_dir.mkdir(exist_ok=True)

    report_path = (
        report_dir
        / f"baseline_quality_{participant_id}_{timestamp_now()}.json"
    )

    report = {
        "verification_version": "2.0",
        "participant_id": participant_id,
        "created_at": datetime.now().isoformat(),
        "calibration_session_id": context["calibration_id"],
        "original_calibration_sha256": file_hash(
            context["calibration_path"]
        ),
        "configuration": context["configuration"],
        "detector_version": "2.0",
        "session_ids": candidates,
        "excluded_session_ids": excluded,
        "required_sessions": required,
        "all_technical_checks_passed": all_passed,
        "protocol_confirmed": False,
        "baseline_sessions_accepted": False,
        "baseline_generated": False,
        "original_controlled_protocol_passed": False,
        "experimental_baseline": True,
        "clinical_validation": False,
        "detection_accuracy_established": False,
        "event_level_ground_truth_available": False,
        "session_reports": session_reports
    }

    save_json(report_path, report)

    print("\n===== FINAL QUALITY SUMMARY =====")

    print("Participant:", participant_id)

    print(
        "Sessions passed:",
        f"{sum(r['passed'] for r in session_reports)}/{required}"
    )

    print(
        "Total technical checks:",
        f"{sum(r.get('checks_passed', 0) for r in session_reports)}"
        f"/{sum(r.get('total_checks', 0) for r in session_reports)}"
    )

    print("Excluded recordings:", len(excluded))
    print("All technical checks passed:", all_passed)
    print("Quality report:", report_path)

    if not all_passed:

        print("Baseline acceptance blocked.")
        print("Profile updated: False")
        return

    verify_source_integrity(
        context,
        session_reports
    )

    print("\nAll recording candidates passed technical checks.")

    print("Review the measurement warnings before acceptance.")

    print(
        "Technical consistency does not establish "
        "blink detection accuracy."
    )

    print(
        "Confirm that the participant was naturally alert "
        "and blinking normally during all sessions."
    )

    print(
        "Accept only if the experimental criteria "
        "and remaining limitations are approved."
    )

    confirmation = input(
        "\nType ACCEPT to accept the experimental sessions, "
        "or press Enter to defer: "
    ).strip()

    if confirmation != "ACCEPT":

        print("Acceptance deferred.")
        print("Profile updated: False")
        print("Baseline sessions accepted: False")
        return

    verify_source_integrity(
        context,
        session_reports
    )

    current_candidates, current_excluded = (
        recording_module.inspect_sessions(context)
    )

    if (
        current_candidates != candidates
        or current_excluded != excluded
    ):

        raise RuntimeError("Recording inventory changed.")

    report["protocol_confirmed"] = True
    report["acceptance_requested"] = True

    acceptance_report_path = (
        report_dir
        / f"baseline_acceptance_{participant_id}_{timestamp_now()}.json"
    )

    acceptance_report = dict(report)

    acceptance_report["baseline_sessions_accepted"] = True

    acceptance_report["technical_report"] = str(
        report_path.relative_to(PROJECT)
    )

    acceptance_report["technical_report_sha256"] = file_hash(
        report_path
    )

    updated = dict(profile)

    updated["completed_sessions"] = required

    updated["session_ids"] = candidates.copy()

    updated["baseline_status"] = "SESSIONS_VERIFIED"

    updated["baseline_sessions_verified_at"] = (
        datetime.now().isoformat()
    )

    updated["baseline_recording_protocol_confirmed"] = True

    updated["baseline_file"] = None

    updated["clinical_validation"] = False

    updated["detection_accuracy_established"] = False

    updated["baseline_configuration"] = dict(
        profile["baseline_configuration"]
    )

    updated["baseline_configuration"].update({
        "camera_backend": "DSHOW",
        "camera_resolution": [640, 480]
    })

    updated["baseline_quality_report"] = str(
        acceptance_report_path.relative_to(PROJECT)
    )

    save_json(
        acceptance_report_path,
        acceptance_report
    )

    updated["baseline_quality_report_sha256"] = file_hash(
        acceptance_report_path
    )

    try:

        backup_path = update_profile(
            profile_path,
            original_profile_bytes,
            updated
        )

    except Exception:

        if profile_path.read_bytes() == original_profile_bytes:

            acceptance_report_path.unlink()

        raise

    # Verify source data after profile acceptance.

    sources_unchanged = True

    for result in session_reports:

        session_dir = (
            context["sessions_dir"]
            / result["session_id"]
        )

        for filename, expected_hash in (
            result["source_file_hashes"].items()
        ):

            if file_hash(session_dir / filename) != expected_hash:

                sources_unchanged = False

    for path, expected_hash in (
        context["protected_hashes"].items()
    ):

        if Path(path) != profile_path:

            if file_hash(Path(path)) != expected_hash:

                sources_unchanged = False

    if not sources_unchanged:

        raise RuntimeError(
            "Source integrity failed after acceptance. "
            "Review the profile and backup."
        )

    print("\n===== BASELINE SESSION ACCEPTANCE =====")

    print("Participant:", participant_id)
    print("Accepted sessions:", required)
    print("Baseline status: SESSIONS_VERIFIED")

    print(
        "Total valid frames:",
        sum(r["valid_frames"] for r in session_reports)
    )

    print(
        "Total blink candidates:",
        sum(r["blink_candidates"] for r in session_reports)
    )

    print("Original recording files preserved: True")
    print("Original calibration preserved: True")
    print("Profile backup verified: True")
    print("Profile updated: True")
    print("Experimental baseline sessions accepted: True")
    print("Personalized baseline generated: False")
    print("Clinical validation: False")
    print("Detection accuracy established: False")
    print("Profile backup:", backup_path)
    print("Acceptance report:", acceptance_report_path)

    print("=======================================")


if __name__ == "__main__":

    try:

        main()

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

        print("\nOperation cancelled.")
        raise SystemExit(1)
