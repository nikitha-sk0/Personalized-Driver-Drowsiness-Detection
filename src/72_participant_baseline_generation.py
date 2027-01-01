
import csv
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

PROJECT = Path(__file__).resolve().parent.parent

original = importlib.import_module(
    "37_personalized_baseline_generation"
)

refined = importlib.import_module(
    "52_baseline_detector_replay"
)

quality = importlib.import_module(
    "71_participant_baseline_quality"
)

FEATURES = original.FEATURES


def require(condition, message):

    if not condition:
        raise ValueError(message)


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


def save_json(path, data):

    with path.open("x", encoding="utf-8") as file:

        json.dump(
            data,
            file,
            indent=4,
            allow_nan=False
        )


def close_enough(a, b, tolerance=0.00001):

    return math.isclose(
        float(a),
        float(b),
        rel_tol=0,
        abs_tol=tolerance
    )


def resolve_file(relative_path, expected_parent):

    path = Path(relative_path)

    require(
        not path.is_absolute(),
        "Absolute source path is not allowed."
    )

    path = (PROJECT / path).resolve()

    require(
        path.parent == expected_parent.resolve(),
        "Source file is outside its expected directory."
    )

    require(
        path.is_file(),
        f"Missing source file: {path}"
    )

    return path


def verify_integrity(protected):

    for path, expected_hash in protected.items():

        require(
            path.is_file()
            and file_hash(path) == expected_hash,
            f"Protected file changed: {path}"
        )


# ==========================================================
# 1. VERIFY PARTICIPANT AND ACCEPTED SESSIONS
# ==========================================================

def prepare_participant():

    participant_id, profile = select_participant()

    paths = get_participant_paths(participant_id)

    participant_dir = paths["participant_dir"].resolve()

    profile_path = paths["profile_path"].resolve()

    expected_dir = (
        PROJECT / "baseline" / "profiles" / participant_id
    )

    require(
        participant_dir == expected_dir
        and profile_path == expected_dir / "profile.json",
        "Invalid participant directory."
    )

    require(
        profile["participant_id"] == participant_id,
        "Participant identity mismatch."
    )

    require(
        profile["consent_confirmed"] is True,
        "Participant consent missing."
    )

    require(
        profile["calibration_status"]
        == "EXPERIMENTAL_BASELINE_APPROVED",
        "Experimental calibration approval missing."
    )

    require(
        profile["experimental_baseline_approved"] is True,
        "Experimental baseline not approved."
    )

    require(
        profile["baseline_status"] == "SESSIONS_VERIFIED",
        "Baseline sessions have not been accepted."
    )

    require(
        profile["baseline_file"] is None,
        "Participant already has a baseline."
    )

    required_sessions = profile["required_sessions"]

    session_ids = profile["session_ids"]

    require(
        required_sessions >= 2
        and profile["completed_sessions"] == required_sessions
        and len(session_ids) == required_sessions
        and len(set(session_ids)) == required_sessions,
        "Incorrect accepted session inventory."
    )

    require(
        profile["baseline_recording_protocol_confirmed"] is True,
        "Baseline recording protocol not confirmed."
    )

    configuration = profile["baseline_configuration"]

    require(
        configuration["detector_version"] == "2.0"
        and configuration["detector_source"]
        == "50_refined_blink_detector"
        and configuration["measurement_method"]
        == "MediaPipe EAR",
        "Incorrect detector configuration."
    )

    require(
        configuration["camera_backend"] == "DSHOW"
        and configuration["camera_resolution"] == [640, 480],
        "Incorrect camera configuration."
    )

    open_threshold = float(
        configuration["open_threshold"]
    )

    closed_threshold = float(
        configuration["closed_threshold"]
    )

    require(
        math.isfinite(open_threshold)
        and math.isfinite(closed_threshold)
        and 0 <= closed_threshold < open_threshold,
        "Invalid personalized thresholds."
    )

    require(
        close_enough(
            configuration["max_transition_seconds"], 0.5
        )
        and close_enough(
            configuration["max_frame_gap_seconds"], 0.2
        ),
        "Unexpected detector timing configuration."
    )

    calibration_path = resolve_file(
        profile["calibration_file"],
        participant_dir / "calibration"
    )

    calibration = read_json(calibration_path)

    require(
        calibration["participant_id"] == participant_id
        and calibration["session_id"]
        == profile["calibration_session_id"],
        "Calibration identity mismatch."
    )

    for key in ["open_threshold", "closed_threshold"]:

        require(
            close_enough(
                calibration[key],
                configuration[key],
                1e-8
            ),
            f"Calibration threshold mismatch: {key}"
        )

    readiness_path = resolve_file(
        profile["calibration_readiness_report"],
        participant_dir / "controlled_validation"
    )

    require(
        file_hash(readiness_path)
        == profile["calibration_readiness_sha256"],
        "Calibration readiness report changed."
    )

    readiness = read_json(readiness_path)

    require(
        readiness["participant_id"] == participant_id
        and readiness["experimental_checks_passed"] is True
        and readiness["calibration_sha256"]
        == file_hash(calibration_path),
        "Calibration readiness evidence mismatch."
    )

    quality_path = resolve_file(
        profile["baseline_quality_report"],
        participant_dir / "quality_reports"
    )

    require(
        file_hash(quality_path)
        == profile["baseline_quality_report_sha256"],
        "Baseline acceptance report changed."
    )

    report = read_json(quality_path)

    require(
        report["participant_id"] == participant_id
        and report["calibration_session_id"]
        == profile["calibration_session_id"]
        and report["session_ids"] == session_ids
        and report["required_sessions"] == required_sessions,
        "Acceptance report identity mismatch."
    )

    require(
        report["all_technical_checks_passed"] is True
        and report["baseline_sessions_accepted"] is True
        and report["protocol_confirmed"] is True,
        "Formal baseline acceptance missing."
    )

    require(
        report["original_calibration_sha256"]
        == file_hash(calibration_path),
        "Accepted calibration has changed."
    )

    require(
        report["detector_version"] == "2.0"
        and report["configuration"]
        == configuration["configuration"],
        "Accepted detector configuration mismatch."
    )

    technical_path = resolve_file(
        report["technical_report"],
        participant_dir / "quality_reports"
    )

    require(
        file_hash(technical_path)
        == report["technical_report_sha256"],
        "Technical quality report changed."
    )

    technical_report = read_json(technical_path)

    require(
        technical_report["participant_id"] == participant_id
        and technical_report["session_ids"] == session_ids
        and technical_report["session_reports"]
        == report["session_reports"]
        and technical_report["all_technical_checks_passed"]
        is True,
        "Technical and acceptance reports disagree."
    )

    reports = {
        item["session_id"]: item
        for item in report["session_reports"]
    }

    require(
        len(report["session_reports"]) == required_sessions
        and set(reports) == set(session_ids),
        "Incorrect session report inventory."
    )

    protected = {
        path: file_hash(path)
        for path in [
            profile_path,
            calibration_path,
            readiness_path,
            quality_path,
            technical_path
        ]
    }

    print("\n===== BASELINE GENERATION PREFLIGHT =====")

    print("Participant:", participant_id)
    print("Participant profile: PASS")
    print("Experimental approval: PASS")
    print("Calibration integrity: PASS")
    print("Readiness report integrity: PASS")
    print("Acceptance report integrity: PASS")
    print("Technical report integrity: PASS")
    print("Accepted sessions:", required_sessions)
    print("Detector version: 2.0")
    print("Webcam required: False")

    return {
        "participant_id": participant_id,
        "participant_dir": participant_dir,
        "profile_path": profile_path,
        "profile": profile,
        "configuration": configuration,
        "calibration_path": calibration_path,
        "quality_path": quality_path,
        "session_ids": session_ids,
        "reports": reports,
        "protected": protected
    }


# ==========================================================
# 2. EXTRACT FEATURES FROM VERIFIED RECORDINGS
# ==========================================================

def extract_session(context, session_id, number):

    profile = context["profile"]

    config = context["configuration"]

    report = context["reports"][session_id]

    session_dir = (
        context["participant_dir"]
        / "sessions"
        / session_id
    )

    require(
        session_dir.resolve() == session_dir
        and session_dir.parent
        == context["participant_dir"] / "sessions",
        "Invalid session directory."
    )

    require(
        report["passed"] is True
        and report["session_number"] == number
        and report["participant_id"]
        == context["participant_id"],
        "Session acceptance mismatch."
    )

    require(
        len(report["checks"]) == 38
        and all(
            value is True
            for value in report["checks"].values()
        ),
        "Session technical verification incomplete."
    )

    expected_files = {
        "session_metadata.json",
        "synchronized_frames.csv",
        "blink_events.csv",
        "rejected_events.csv"
    }

    require(
        set(report["source_file_hashes"]) == expected_files,
        "Unexpected source file inventory."
    )

    for filename, expected_hash in (
        report["source_file_hashes"].items()
    ):

        path = session_dir / filename

        require(
            path.is_file()
            and not path.is_symlink()
            and path.resolve().parent == session_dir
            and file_hash(path) == expected_hash,
            f"Source integrity failed: {filename}"
        )

        context["protected"][path] = expected_hash

    metadata = read_json(
        session_dir / "session_metadata.json"
    )

    frames = read_csv(
        session_dir / "synchronized_frames.csv"
    )

    events = read_csv(
        session_dir / "blink_events.csv"
    )

    require(
        metadata["participant_id"]
        == context["participant_id"]
        and metadata["session_id"] == session_id
        and metadata["calibration_session_id"]
        == profile["calibration_session_id"],
        "Recording identity mismatch."
    )

    require(
        metadata["recording_status"] == "COMPLETED"
        and metadata["recording_type"]
        == "PERSONALIZED_BASELINE"
        and metadata["detector_version"] == "2.0"
        and metadata["configuration"]
        == config["configuration"],
        "Incorrect recording configuration."
    )

    require(
        metadata["calibration_sha256"]
        == file_hash(context["calibration_path"]),
        "Recording calibration hash mismatch."
    )

    for key in [
        "open_threshold",
        "closed_threshold",
        "max_transition_seconds",
        "max_frame_gap_seconds"
    ]:

        require(
            close_enough(
                metadata[key], config[key], 1e-8
            ),
            f"Recording configuration mismatch: {key}"
        )

    require(
        len(frames) == metadata["total_frames"]
        and len(events) == metadata["complete_events"],
        "Recording count mismatch."
    )

    # Reuse the existing refined feature extraction.
    # No detector replay or new formulas.

    result = refined.extract_features(
        events,
        frames,
        config,
        profile["session_duration_seconds"]
    )

    features = result["features"]

    observation = result["observation"]

    require(
        set(features) == set(FEATURES)
        and len(features) == 8,
        "Incorrect feature inventory."
    )

    require(
        all(
            math.isfinite(value) and value >= 0
            for value in features.values()
        )
        and features["perclos"] <= 100,
        "Invalid feature measurements."
    )

    for key in [
        "blink_candidates",
        "extended_closures",
        "prolonged_closures"
    ]:

        require(
            result[key] == report[key],
            f"Verified event count mismatch: {key}"
        )

    require(
        close_enough(
            observation["valid_observation_seconds"],
            report["valid_observation_seconds"],
            0.03
        ),
        "Verified observation duration mismatch."
    )

    minimum_coverage = (
        profile["minimum_time_coverage_percent"]
    )

    require(
        observation["time_coverage_percent"]
        >= minimum_coverage,
        "Insufficient valid observation coverage."
    )

    require(
        observation["known_state_coverage_percent"]
        >= minimum_coverage,
        "Insufficient known eye-state coverage."
    )

    result.update({
        "session_number": number,
        "session_id": session_id,
        "valid_frames": report["valid_frames"],
        "rejected_events": report["rejected_events"],
        "rejection_percent": report["rejection_percent"],
        "subframe_closed_durations":
            report["subframe_closed_durations"],
        "recovered_reopenings":
            report["recovered_reopenings"],
        "quality_warnings": report["warnings"]
    })

    print(f"\n===== SESSION {number} =====")

    print("Session ID:", session_id)
    print("Source file integrity: PASS")
    print("Feature extraction: PASS")

    for name, value in features.items():

        print(
            f"{name:25s}: "
            f"{value:.6f} {FEATURES[name]}"
        )

    print(
        "Known state coverage:",
        round(
            observation["known_state_coverage_percent"],
            4
        )
    )

    print("Blink candidates:", result["blink_candidates"])

    return result


# ==========================================================
# 3. GENERATE PERSONALIZED BASELINE STATISTICS
# ==========================================================

def build_baseline(context, sessions):

    profile = context["profile"]

    # Reuse original statistical calculations.

    statistics = original.calculate_baseline(sessions)

    require(
        len(statistics) == 8,
        "Incorrect baseline feature count."
    )

    for name, data in statistics.items():

        require(
            data["sample_count"] == len(sessions)
            and len(data["session_values"]) == len(sessions),
            f"Invalid sample count: {name}"
        )

        require(
            all(
                math.isfinite(data[key])
                for key in [
                    "mean",
                    "standard_deviation",
                    "median",
                    "minimum",
                    "maximum"
                ]
            ),
            f"Invalid baseline statistics: {name}"
        )

        require(
            data["minimum"]
            <= data["mean"]
            <= data["maximum"] + 1e-12
            and data["standard_deviation"] >= 0,
            f"Inconsistent statistics: {name}"
        )

        require(
            data["zero_variance"]
            == (data["standard_deviation"] == 0),
            f"Incorrect zero variance flag: {name}"
        )

    total_frames = sum(
        session["valid_frames"]
        for session in sessions
    )

    total_blinks = sum(
        session["blink_candidates"]
        for session in sessions
    )

    total_observation = sum(
        session["observation"]["valid_observation_seconds"]
        for session in sessions
    )

    total_subframe = sum(
        session["subframe_closed_durations"]
        for session in sessions
    )

    total_rejected = sum(
        session["rejected_events"]
        for session in sessions
    )

    zero_variance = [
        name
        for name, data in statistics.items()
        if data["zero_variance"]
    ]

    detector_path = (
        PROJECT / "src" / "50_refined_blink_detector.py"
    )

    context["protected"][detector_path] = file_hash(
        detector_path
    )

    baseline = {
        "participant_id": context["participant_id"],
        "baseline_version": "2.0",
        "baseline_status": "PROVISIONAL",
        "activation_status":
            "PENDING_INDEPENDENT_LOADING_VERIFICATION",
        "generated_at": datetime.now().isoformat(),
        "calibration_session_id":
            profile["calibration_session_id"],
        "configuration": dict(context["configuration"]),
        "session_ids": context["session_ids"],
        "session_count": len(sessions),
        "session_duration_seconds":
            profile["session_duration_seconds"],
        "total_valid_frames": total_frames,
        "total_blink_candidates": total_blinks,
        "total_valid_observation_seconds": total_observation,
        "pooled_blink_rate":
            total_blinks / (total_observation / 60),
        "subframe_closed_duration_estimates": total_subframe,
        "total_rejected_events": total_rejected,
        "feature_count": len(statistics),
        "baseline_statistics": statistics,
        "session_features": sessions,
        "zero_variance_features": zero_variance,

        "feature_definitions": {
            "blink_duration":
                "Mean duration of short closure candidates.",
            "eye_closing_time":
                "Mean closing time of short candidates.",
            "eye_reopening_time":
                "Mean reopening time of short candidates.",
            "closed_eye_time":
                "Mean hysteresis-defined closed duration "
                "of short closure candidates. Brief unsuccessful "
                "reopening transitions may be included.",
            "long_closure_count":
                "Completed events with closed duration "
                "of at least one second.",
            "blink_rate":
                "Short closure candidates per valid minute.",
            "blink_variability":
                "Population standard deviation of "
                "short candidate durations.",
            "perclos":
                "Percentage of known eye-state observation "
                "time classified CLOSED using the previous "
                "frame state. Ordinary blinks are included."
        },

        "statistical_method": {
            "session_weighting": "equal",
            "between_session_standard_deviation": "sample",
            "within_session_blink_variability": "population"
        },

        "quality_report":
            profile["baseline_quality_report"],

        "quality_report_sha256":
            profile["baseline_quality_report_sha256"],

        "version_history": {
            "generation_method":
                "DIRECT_REFINED_DETECTOR_RECORDINGS",
            "previous_baseline_version": None,
            "previous_baseline_file": None,
            "previous_detector": None,
            "refined_detector": "2.0",
            "refined_detector_sha256":
                file_hash(detector_path),
            "replay_required": False,
            "original_recordings_reused": True,
            "calibration_changed": False,
            "thresholds_changed": False,
            "new_recordings_collected": False
        },

        "experimental_baseline": True,
        "clinical_validation": False,
        "driving_validation": False,
        "detection_accuracy_established": False,
        "event_level_ground_truth_available": False,
        "original_controlled_protocol_passed": False,

        "limitations": [
            "Limited recordings from one participant.",
            "Eye timing measurements are EAR-based estimates.",
            "Some durations are shorter than one frame interval.",
            "PERCLOS is an experimental proxy.",
            "Zero variance requires special deviation handling.",
            "Rejected closure candidates may include missed blinks.",
            "Some sessions exceeded the rejection review threshold.",
            "Brief unsuccessful reopening transitions may be "
            "included in closed-eye duration.",
            "Experimental readiness criteria were revised after "
            "the original controlled count protocol did not pass.",
            "Independent loading and live compatibility "
            "verification remain pending.",
            "No clinical or real-driving validation."
        ]
    }

    return baseline


# ==========================================================
# 4. SAVE BASELINE AND REPORTS
# ==========================================================

def save_baseline_outputs(context, baseline):

    participant_dir = context["participant_dir"]

    output_dir = participant_dir / "generated_baselines"

    require(
        output_dir.resolve() == output_dir,
        "Invalid baseline output directory."
    )

    output_dir.mkdir(exist_ok=True)

    baseline_path = (
        output_dir / "personalized_baseline_v2.json"
    )

    session_csv = (
        output_dir / "baseline_session_features_v2.csv"
    )

    statistics_csv = (
        output_dir / "baseline_statistics_v2.csv"
    )

    report_path = (
        output_dir
        / f"baseline_generation_{timestamp_now()}.json"
    )

    output_paths = [
        baseline_path,
        session_csv,
        statistics_csv,
        report_path
    ]

    require(
        not any(path.exists() for path in output_paths),
        "Baseline outputs already exist. "
        "Do not overwrite existing evidence."
    )

    verify_integrity(context["protected"])

    original.save_session_csv(
        session_csv,
        baseline["session_features"]
    )

    original.save_baseline_csv(
        statistics_csv,
        baseline["baseline_statistics"]
    )

    save_json(baseline_path, baseline)

    require(
        read_json(baseline_path) == baseline,
        "Saved baseline verification failed."
    )

    session_rows = read_csv(session_csv)

    statistics_rows = read_csv(statistics_csv)

    require(
        len(session_rows) == baseline["session_count"]
        and len(statistics_rows) == 8,
        "Saved CSV row count mismatch."
    )

    for row, session in zip(
        session_rows, baseline["session_features"]
    ):

        require(
            row["session_id"] == session["session_id"],
            "Session CSV identity mismatch."
        )

        for name in FEATURES:

            require(
                close_enough(
                    row[name],
                    session["features"][name],
                    1e-10
                ),
                f"Session CSV mismatch: {name}"
            )

    for row in statistics_rows:

        name = row["parameter"]

        data = baseline["baseline_statistics"][name]

        for key in [
            "mean",
            "standard_deviation",
            "median",
            "minimum",
            "maximum"
        ]:

            require(
                close_enough(
                    row[key], data[key], 1e-10
                ),
                f"Statistics CSV mismatch: {name}/{key}"
            )

    verify_integrity(context["protected"])

    report = {
        "participant_id": context["participant_id"],
        "created_at": datetime.now().isoformat(),
        "generation_status": "GENERATED_PENDING_ACTIVATION",
        "baseline_version": "2.0",
        "baseline_file":
            str(baseline_path.relative_to(PROJECT)),
        "baseline_sha256": file_hash(baseline_path),
        "session_features_file":
            str(session_csv.relative_to(PROJECT)),
        "session_features_sha256": file_hash(session_csv),
        "baseline_statistics_file":
            str(statistics_csv.relative_to(PROJECT)),
        "baseline_statistics_sha256":
            file_hash(statistics_csv),
        "accepted_sessions": baseline["session_count"],
        "feature_count": baseline["feature_count"],
        "total_valid_frames": baseline["total_valid_frames"],
        "total_blink_candidates":
            baseline["total_blink_candidates"],
        "zero_variance_features":
            baseline["zero_variance_features"],
        "protected_source_files": {
            str(path.relative_to(PROJECT)): digest
            for path, digest
            in context["protected"].items()
        },
        "protected_sources_unchanged": True,
        "baseline_json_verified": True,
        "csv_outputs_verified": True,
        "independent_loading_verified": False,
        "baseline_activated": False,
        "profile_updated": False,
        "clinical_validation": False,
        "detection_accuracy_established": False
    }

    save_json(report_path, report)

    return {
        "baseline_path": baseline_path,
        "session_csv": session_csv,
        "statistics_csv": statistics_csv,
        "report_path": report_path
    }


# ==========================================================
# 5. MAIN PROGRAM
# ==========================================================

def main():

    context = prepare_participant()

    sessions = []

    for number, session_id in enumerate(
        context["session_ids"], start=1
    ):

        result = extract_session(
            context,
            session_id,
            number
        )

        sessions.append(result)

    baseline = build_baseline(
        context,
        sessions
    )

    print("\n===== PERSONALIZED BASELINE STATISTICS =====")

    print(
        f"{'Parameter':25s}"
        f"{'Mean':>14s}"
        f"{'Std Dev':>14s}"
    )

    print("-" * 53)

    for name, data in (
        baseline["baseline_statistics"].items()
    ):

        print(
            f"{name:25s}"
            f"{data['mean']:14.6f}"
            f"{data['standard_deviation']:14.6f}"
        )

    outputs = save_baseline_outputs(
        context,
        baseline
    )

    verify_integrity(context["protected"])

    print("\n===== BASELINE GENERATION SUMMARY =====")

    print("Participant:", context["participant_id"])
    print("Baseline version:", baseline["baseline_version"])
    print("Accepted sessions:", baseline["session_count"])
    print("Parameters generated:", baseline["feature_count"])

    print(
        "Session feature values:",
        baseline["session_count"]
        * baseline["feature_count"]
    )

    print("Total valid frames:", baseline["total_valid_frames"])

    print(
        "Total blink candidates:",
        baseline["total_blink_candidates"]
    )

    print(
        "Total rejected candidates:",
        baseline["total_rejected_events"]
    )

    print(
        "Total observation seconds:",
        round(
            baseline["total_valid_observation_seconds"],
            4
        )
    )

    print(
        "Pooled blink rate:",
        round(baseline["pooled_blink_rate"], 6)
    )

    print(
        "Subframe duration estimates:",
        baseline["subframe_closed_duration_estimates"]
    )

    print(
        "Zero variance features:",
        baseline["zero_variance_features"]
    )

    print(
        "Protected source files verified:",
        len(context["protected"])
    )

    print("Baseline JSON verification: PASS")
    print("CSV output verification: PASS")
    print("Protected sources unchanged: True")
    print("Personalized baseline generated: True")
    print("Independent loading verified: False")
    print("Baseline activated: False")
    print("Profile updated: False")
    print("Clinical validation: False")
    print("Detection accuracy established: False")

    print("\nBaseline JSON:", outputs["baseline_path"])
    print("Session features CSV:", outputs["session_csv"])
    print("Baseline statistics CSV:", outputs["statistics_csv"])
    print("Generation report:", outputs["report_path"])

    print("\nNEXT: Independent baseline loading verification")

    print("============================================")


if __name__ == "__main__":

    try:

        main()

    except (
        ValueError,
        OSError,
        KeyError,
        TypeError,
        RuntimeError,
        ImportError
    ) as error:

        print("\nERROR:", error)
        raise SystemExit(1)

    except KeyboardInterrupt:

        print("\nOperation cancelled.")
        raise SystemExit(1)
