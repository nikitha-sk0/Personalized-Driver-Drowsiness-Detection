import json
import math
import hashlib
import importlib

from pathlib import Path
from datetime import datetime

from participant_manager import (
    select_participant,
    get_participant_paths
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent

validator = importlib.import_module(
    "66_participant_controlled_validation"
)

MINIMUM_COVERAGE = 90.0
MINIMUM_RECORDINGS = 2


def read_json(path):
    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def file_hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def assess_recording(
    session_dir,
    participant_id,
    calibration,
    calibration_hash,
    report_path
):

    metadata = read_json(
        session_dir / "session_metadata.json"
    )

    report = read_json(report_path)

    events = validator.read_csv(
        session_dir / "blink_events.csv"
    )

    frames = validator.read_csv(
        session_dir / "synchronized_frames.csv"
    )

    duration = float(metadata["duration_seconds"])

    if not math.isfinite(duration) or duration <= 0:
        raise ValueError("Invalid recording duration.")

    event_results = validator.validate_events(
        events, duration
    )

    frame_results = validator.validate_frames(
        frames,
        participant_id,
        session_dir.name,
        duration
    )

    checks = {
        "participant_identity": (
            metadata["participant_id"] == participant_id
            and report["participant_id"] == participant_id
            and frame_results["ownership_valid"]
        ),

        "session_identity": (
            metadata["session_id"] == session_dir.name
            and report["session_id"] == session_dir.name
        ),

        "calibration_identity": (
            metadata["calibration_session_id"]
            == calibration["session_id"]
        ),

        "calibration_integrity": (
            metadata["calibration_sha256"]
            == calibration_hash
        ),

        "threshold_consistency": all(
            math.isclose(
                float(metadata[key]),
                float(calibration[key]),
                rel_tol=0,
                abs_tol=1e-8
            )
            for key in (
                "open_threshold",
                "closed_threshold"
            )
        ),

        "recording_completed": (
            metadata["recording_status"] == "COMPLETED"
            and metadata["stop_reason"] == "USER_FINISHED"
            and metadata["protocol_completion_confirmed"]
            is True
        ),

        "previous_data_validation": (
            report["data_validation_passed"] is True
            and len(report["data_checks"]) == 20
            and all(
                value is True
                for value in report["data_checks"].values()
            )
        ),

        "event_count_consistency": (
            len(events) == metadata["complete_events"]
            == report["detected_events"]
        ),

        "frame_count_consistency": (
            len(frames) == metadata["total_frames"]
            and frame_results["valid_frames"]
            == metadata["valid_frames"]
        ),

        "minimum_frame_coverage": (
            frame_results["coverage"] >= MINIMUM_COVERAGE
            and math.isclose(
                frame_results["coverage"],
                float(metadata["frame_coverage_percent"]),
                rel_tol=0,
                abs_tol=0.01
            )
        ),

        "frame_measurements_valid": (
            frame_results["timestamps_valid"]
            and frame_results["measurements_valid"]
        ),

        "event_measurements_valid": (
            event_results["timing_valid"]
            and event_results["classification_valid"]
        ),

        "classification_consistency": (
            event_results["short_closures"]
            == metadata["short_closure_candidates"]
            and event_results["extended_closures"]
            == metadata["extended_closures"]
            and event_results["long_closures"]
            == metadata["long_closures"]
        ),

        "detector_configuration": (
            metadata["detector_version"] == "2.0"
            and metadata["measurement_method"]
            == "MediaPipe EAR"
            and metadata["max_frame_gap_seconds"] == 0.2
            and metadata["max_transition_seconds"] == 0.5
        ),

        "short_closure_evidence": (
            event_results["short_closures"] >= 10
        ),

        "long_closure_count_match": (
            event_results["long_closures"] == 3
        )
    }

    return {
        "session_id": session_dir.name,
        "duration_seconds": duration,
        "total_frames": len(frames),
        "valid_frames": frame_results["valid_frames"],
        "frame_coverage": frame_results["coverage"],
        "complete_events": len(events),
        "short_closures": event_results["short_closures"],
        "extended_closures": event_results["extended_closures"],
        "long_closures": event_results["long_closures"],
        "rejected_events": metadata["rejected_events"],
        "rejection_reasons": metadata["rejection_reasons"],
        "recovered_reopenings": metadata["recovered_reopenings"],
        "original_protocol_passed": report["protocol_count_match"],
        "original_validation_status": report["validation_status"],
        "checks": checks,
        "checks_passed": sum(checks.values()),
        "total_checks": len(checks),
        "experimental_checks_passed": all(checks.values()),
        "validation_report": str(
            report_path.relative_to(PROJECT_ROOT)
        )
    }


def main():

    participant_id, profile = select_participant()

    paths = get_participant_paths(participant_id)

    participant_dir = Path(
        paths["participant_dir"]
    ).resolve()

    profile_path = Path(
        paths["profile_path"]
    ).resolve()

    if profile["consent_confirmed"] is not True:
        raise ValueError("Participant consent required.")

    if profile["calibration_status"] != "PROVISIONAL":
        raise ValueError("Provisional calibration required.")

    if (
        profile["baseline_status"] != "PENDING"
        or profile["completed_sessions"] != 0
        or profile["baseline_file"] is not None
    ):
        raise ValueError("Existing baseline data detected.")

    reference = Path(profile["calibration_file"])

    if reference.is_absolute():
        raise ValueError("Invalid calibration path.")

    calibration_path = (
        PROJECT_ROOT / reference
    ).resolve()

    if calibration_path.parent != (
        participant_dir / "calibration"
    ).resolve():
        raise ValueError("Calibration ownership path mismatch.")

    calibration = read_json(calibration_path)

    if calibration["participant_id"] != participant_id:
        raise ValueError("Calibration ownership mismatch.")

    if (
        calibration["session_id"]
        != profile["calibration_session_id"]
    ):
        raise ValueError("Calibration session mismatch.")

    open_threshold = float(calibration["open_threshold"])
    closed_threshold = float(calibration["closed_threshold"])

    if not (
        math.isfinite(open_threshold)
        and math.isfinite(closed_threshold)
        and 0 <= closed_threshold < open_threshold
    ):
        raise ValueError("Invalid calibration thresholds.")

    for key in ("open_threshold", "closed_threshold"):

        if not math.isclose(
            float(calibration[key]),
            float(profile["calibration_thresholds"][key]),
            rel_tol=0,
            abs_tol=1e-8
        ):
            raise ValueError("Linked threshold mismatch.")

    calibration_hash = file_hash(calibration_path)

    validation_dir = (
        participant_dir / "controlled_validation"
    )

    if not validation_dir.is_dir():
        raise ValueError("No controlled recordings found.")

    sessions = sorted(
        path for path in validation_dir.iterdir()
        if path.is_dir() and not path.is_symlink()
    )

    protected_files = [
        profile_path,
        calibration_path
    ]

    for session in sessions:

        protected_files.extend(
            path for path in session.iterdir()
            if path.is_file()
        )

    original_hashes = {
        str(path): file_hash(path)
        for path in protected_files
    }

    results = []
    excluded_sessions = []
    blocking_sessions = []

    for session in sessions:

        metadata_path = (
            session / "session_metadata.json"
        )

        if not metadata_path.is_file():

            blocking_sessions.append({
                "session_id": session.name,
                "reason": "Missing session metadata"
            })

            continue

        metadata = read_json(metadata_path)

        if (
            metadata["participant_id"] != participant_id
            or metadata["session_id"] != session.name
        ):
            raise ValueError(
                f"Session ownership mismatch: {session.name}"
            )

        if metadata["recording_status"] == "INCOMPLETE":

            excluded_sessions.append({
                "session_id": session.name,
                "reason": "Incomplete recording",
                "protocol_confirmed": metadata[
                    "protocol_completion_confirmed"
                ],
                "detected_events": metadata["complete_events"]
            })

            continue

        if (
            metadata["recording_status"] != "COMPLETED"
            or metadata["protocol_completion_confirmed"]
            is not True
        ):

            blocking_sessions.append({
                "session_id": session.name,
                "reason": "Invalid recording completion status"
            })

            continue

        reports = sorted(
            session.glob(
                "controlled_validation_report_*.json"
            ),
            reverse=True
        )

        if not reports:

            blocking_sessions.append({
                "session_id": session.name,
                "reason": "Completed recording not validated"
            })

            continue

        result = assess_recording(
            session,
            participant_id,
            calibration,
            calibration_hash,
            reports[0]
        )

        results.append(result)

    integrity_passed = all(
        file_hash(Path(path)) == original_hash
        for path, original_hash in original_hashes.items()
    )

    experimental_checks_passed = (
        len(results) >= MINIMUM_RECORDINGS
        and not blocking_sessions
        and all(
            result["experimental_checks_passed"]
            for result in results
        )
        and integrity_passed
    )

    original_protocol_passed = (
        len(results) >= MINIMUM_RECORDINGS
        and not blocking_sessions
        and all(
            result["original_protocol_passed"]
            for result in results
        )
    )

    if experimental_checks_passed:

        status = "EXPERIMENTAL_READINESS_CANDIDATE"

    else:

        status = "FURTHER_REVIEW_REQUIRED"

    total_frames = sum(
        result["total_frames"]
        for result in results
    )

    valid_frames = sum(
        result["valid_frames"]
        for result in results
    )

    overall_coverage = (
        valid_frames / total_frames * 100
        if total_frames else 0.0
    )

    report = {
        "participant_id": participant_id,
        "created_at": datetime.now().isoformat(),
        "assessment_version": "2.0",
        "assessment_status": status,
        "recordings_discovered": len(sessions),
        "recordings_assessed": len(results),
        "recordings_excluded": len(excluded_sessions),
        "excluded_sessions": excluded_sessions,
        "blocking_sessions": blocking_sessions,
        "recording_results": results,
        "calibration_session_id": calibration["session_id"],
        "calibration_sha256": calibration_hash,
        "open_threshold": open_threshold,
        "closed_threshold": closed_threshold,
        "detector_version": "2.0",
        "max_frame_gap_seconds": 0.2,
        "max_transition_seconds": 0.5,
        "total_frames": total_frames,
        "valid_frames": valid_frames,
        "overall_frame_coverage": overall_coverage,
        "experimental_checks_passed": experimental_checks_passed,
        "original_protocol_passed": original_protocol_passed,
        "protected_files_unchanged": integrity_passed,
        "event_level_ground_truth_available": False,
        "detection_accuracy_established": False,
        "clinical_validation": False,
        "baseline_eligible": False,
        "experimental_baseline_approval_required": True,
        "profile_updated": False,
        "thresholds_updated": False
    }

    report_path = validation_dir / (
        "calibration_readiness_"
        + datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        + ".json"
    )

    with report_path.open("x", encoding="utf-8") as file:

        json.dump(
            report,
            file,
            indent=4,
            allow_nan=False
        )

    print("\n" + "=" * 65)
    print("PARTICIPANT CALIBRATION READINESS")
    print("=" * 65)

    print("Participant:", participant_id)
    print("Recordings discovered:", len(sessions))
    print("Recordings assessed:", len(results))
    print("Recordings excluded:", len(excluded_sessions))
    print("Blocking sessions:", len(blocking_sessions))

    print("\n--- EXCLUDED RECORDINGS ---")

    for item in excluded_sessions:

        print(
            item["session_id"],
            "|",
            item["reason"]
        )

    for item in blocking_sessions:

        print(
            "BLOCKER:",
            item["session_id"],
            "|",
            item["reason"]
        )

    for index, result in enumerate(results, start=1):

        print(f"\n--- RECORDING {index} ---")
        print("Session:", result["session_id"])

        print(
            "Experimental checks:",
            f"{result['checks_passed']}/"
            f"{result['total_checks']}"
        )

        print("Frame coverage:", result["frame_coverage"])
        print("Short closures:", result["short_closures"])
        print("Extended closures:", result["extended_closures"])
        print("Long closures:", result["long_closures"])
        print("Rejected events:", result["rejected_events"])

        print(
            "Original protocol passed:",
            result["original_protocol_passed"]
        )

        for name, passed in result["checks"].items():

            if not passed:
                print("FAILED CHECK:", name)

    print("\n--- CONSOLIDATED SUMMARY ---")

    print("Total frames:", total_frames)
    print("Valid frames:", valid_frames)
    print("Overall frame coverage:", overall_coverage)

    print("Open threshold:", round(open_threshold, 6))
    print("Closed threshold:", round(closed_threshold, 6))

    print(
        "Experimental checks passed:",
        experimental_checks_passed
    )

    print(
        "Original protocol passed:",
        original_protocol_passed
    )

    print("Protected files unchanged:", integrity_passed)
    print("Assessment status:", status)
    print("Detection accuracy established: False")
    print("Clinical validation: False")
    print("Profile updated: False")
    print("Baseline eligible: False")
    print("Experimental baseline approval required: True")
    print("\nReport:", report_path)

    print("=" * 65)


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

        print("\nAssessment cancelled.")
        raise SystemExit(1)