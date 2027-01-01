
import json
import math
import hashlib
import statistics
import importlib

from pathlib import Path
from datetime import datetime

from participant_manager import (
    select_participant,
    load_participant,
    get_participant_paths
)

PROJECT = Path(__file__).resolve().parent.parent

original_loader = importlib.import_module(
    "38_baseline_loading"
)

generation_module = importlib.import_module(
    "72_participant_baseline_generation"
)

quality_module = importlib.import_module(
    "71_participant_baseline_quality"
)

FEATURES = original_loader.EXPECTED_FEATURES

LOADER_VERSION = "3.0"

TOLERANCE = 1e-8


def require(condition, message):

    if not condition:
        raise ValueError(message)


def load_json(path):

    require(
        path.is_file(),
        f"Missing file: {path}"
    )

    return json.loads(
        path.read_text(encoding="utf-8-sig")
    )


def file_hash(path):

    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest()


def approximately_equal(a, b):

    return math.isclose(
        float(a),
        float(b),
        rel_tol=0,
        abs_tol=TOLERANCE
    )


def timestamp_now():

    return datetime.now().strftime(
        "%Y%m%d_%H%M%S_%f"
    )


def save_json(path, data):

    content = json.dumps(
        data,
        indent=4,
        allow_nan=False
    )

    with path.open("x", encoding="utf-8") as file:

        file.write(content)


def resolve_project_file(relative_path):

    path = Path(relative_path)

    require(
        not path.is_absolute(),
        "Absolute source path is not allowed."
    )

    resolved = (PROJECT / path).resolve()

    require(
        resolved.is_relative_to(PROJECT)
        and resolved.is_file(),
        f"Invalid source path: {relative_path}"
    )

    return resolved


# ==========================================================
# 1. DYNAMIC BASELINE LOADER
# ==========================================================

def load_personalized_baseline(
    participant_id,
    verbose=True,
    require_active=True
):

    profile = load_participant(participant_id)

    participant_id = profile["participant_id"]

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

    output_dir = (
        participant_dir / "generated_baselines"
    )

    require(
        output_dir.resolve() == output_dir
        and output_dir.is_dir(),
        "Invalid generated baseline directory."
    )

    baseline_path = (
        output_dir / "personalized_baseline_v2.json"
    )

    generation_reports = sorted(
        output_dir.glob("baseline_generation_*.json")
    )

    require(
        len(generation_reports) == 1,
        "Expected exactly one baseline generation report."
    )

    generation_path = generation_reports[0]

    baseline = load_json(baseline_path)

    generation = load_json(generation_path)

    config = baseline["configuration"]

    history = baseline["version_history"]

    sessions = baseline["session_features"]

    baseline_statistics = baseline["baseline_statistics"]

    checks = []

    protected = {}

    def check(condition, message):

        require(condition, message)

        checks.append(message)

        if verbose:

            print(f"[PASS] {message}")

    def protect(path):

        require(
            path.is_file()
            and not path.is_symlink()
            and path.resolve() == path,
            f"Invalid protected file: {path}"
        )

        protected[path] = file_hash(path)

    for path in [
        profile_path,
        baseline_path,
        generation_path
    ]:

        protect(path)

    # ------------------------------------------------------
    # Participant and activation status
    # ------------------------------------------------------

    check(
        profile["consent_confirmed"] is True,
        "Participant consent verified."
    )

    check(
        profile["experimental_baseline_approved"] is True
        and profile["calibration_status"]
        == "EXPERIMENTAL_BASELINE_APPROVED",
        "Experimental approval verified."
    )

    check(
        baseline["participant_id"]
        == generation["participant_id"]
        == participant_id,
        "Baseline participant identity verified."
    )

    active = (
        profile["baseline_status"]
        == "GENERATED_PROVISIONAL"
        and profile.get("baseline_activated") is True
    )

    if require_active:

        check(
            active,
            "Participant baseline is active."
        )

    if active:

        check(
            resolve_project_file(
                profile["baseline_file"]
            ) == baseline_path
            and profile["baseline_sha256"]
            == file_hash(baseline_path),
            "Active baseline reference verified."
        )

    else:

        check(
            profile["baseline_status"]
            == "SESSIONS_VERIFIED"
            and profile["baseline_file"] is None,
            "Candidate baseline state verified."
        )

    check(
        baseline["baseline_version"] == "2.0"
        and generation["baseline_version"] == "2.0",
        "Baseline version verified."
    )

    check(
        baseline["baseline_status"] == "PROVISIONAL",
        "Provisional baseline status verified."
    )

    check(
        baseline["activation_status"]
        == "PENDING_INDEPENDENT_LOADING_VERIFICATION",
        "Original candidate artifact preserved."
    )

    # ------------------------------------------------------
    # Generation report integrity
    # ------------------------------------------------------

    check(
        generation["generation_status"]
        == "GENERATED_PENDING_ACTIVATION"
        and generation["baseline_activated"] is False,
        "Original generation status verified."
    )

    check(
        resolve_project_file(
            generation["baseline_file"]
        ) == baseline_path
        and generation["baseline_sha256"]
        == file_hash(baseline_path),
        "Generated baseline SHA256 verified."
    )

    check(
        generation["protected_sources_unchanged"] is True
        and generation["baseline_json_verified"] is True
        and generation["csv_outputs_verified"] is True,
        "Generation verification evidence confirmed."
    )

    # ------------------------------------------------------
    # Verify original source hashes
    # ------------------------------------------------------

    source_hashes = generation[
        "protected_source_files"
    ]

    check(
        len(source_hashes) >= 6,
        "Protected source inventory present."
    )

    for relative_path, expected_hash in (
        source_hashes.items()
    ):

        source_path = resolve_project_file(
            relative_path
        )

        if source_path == profile_path and active:

            backup_path = resolve_project_file(
                profile["baseline_activation_profile_backup"]
            )

            check(
                backup_path.parent == participant_dir
                and file_hash(backup_path) == expected_hash,
                "Pre-activation profile backup verified."
            )

            protect(backup_path)

        else:

            check(
                file_hash(source_path) == expected_hash,
                f"Source preserved: {source_path.name}"
            )

            protect(source_path)

    # ------------------------------------------------------
    # Version history and detector
    # ------------------------------------------------------

    check(
        history["generation_method"]
        == "DIRECT_REFINED_DETECTOR_RECORDINGS"
        and history["previous_baseline_version"] is None
        and history["replay_required"] is False,
        "Direct V2 generation history verified."
    )

    check(
        history["original_recordings_reused"] is True
        and history["new_recordings_collected"] is False
        and history["calibration_changed"] is False
        and history["thresholds_changed"] is False,
        "Recording provenance verified."
    )

    detector_path = (
        PROJECT / "src" / "50_refined_blink_detector.py"
    )

    check(
        file_hash(detector_path)
        == history["refined_detector_sha256"],
        "Refined detector source verified."
    )

    protect(detector_path)

    # ------------------------------------------------------
    # Session inventory
    # ------------------------------------------------------

    required = profile["required_sessions"]

    check(
        baseline["session_count"]
        == profile["completed_sessions"]
        == generation["accepted_sessions"]
        == required
        == len(sessions),
        "Accepted session count verified."
    )

    check(
        baseline["session_ids"]
        == profile["session_ids"]
        == [
            session["session_id"]
            for session in sessions
        ]
        and len(set(baseline["session_ids"])) == required,
        "Accepted session identities verified."
    )

    reference_duration = baseline[
        "session_duration_seconds"
    ]

    check(
        reference_duration
        == profile["session_duration_seconds"]
        and reference_duration > 0,
        "Reference observation duration verified."
    )

    # ------------------------------------------------------
    # Calibration and quality acceptance
    # ------------------------------------------------------

    calibration_path = resolve_project_file(
        profile["calibration_file"]
    )

    calibration = load_json(calibration_path)

    check(
        calibration_path.parent
        == participant_dir / "calibration"
        and calibration["participant_id"] == participant_id
        and calibration["session_id"]
        == baseline["calibration_session_id"]
        == profile["calibration_session_id"],
        "Calibration identity verified."
    )

    protect(calibration_path)

    quality_path = resolve_project_file(
        baseline["quality_report"]
    )

    acceptance = load_json(quality_path)

    check(
        quality_path.parent
        == participant_dir / "quality_reports"
        and baseline["quality_report"]
        == profile["baseline_quality_report"]
        and file_hash(quality_path)
        == baseline["quality_report_sha256"]
        == profile["baseline_quality_report_sha256"],
        "Acceptance report integrity verified."
    )

    check(
        acceptance["participant_id"] == participant_id
        and acceptance["session_ids"]
        == baseline["session_ids"]
        and acceptance["baseline_sessions_accepted"] is True
        and acceptance["all_technical_checks_passed"] is True
        and acceptance["protocol_confirmed"] is True,
        "Accepted recording evidence verified."
    )

    check(
        acceptance["original_calibration_sha256"]
        == file_hash(calibration_path),
        "Accepted calibration hash verified."
    )

    protect(quality_path)

    technical_path = resolve_project_file(
        acceptance["technical_report"]
    )

    check(
        technical_path.parent
        == participant_dir / "quality_reports"
        and file_hash(technical_path)
        == acceptance["technical_report_sha256"],
        "Technical verification report preserved."
    )

    technical_report = load_json(technical_path)

    check(
        technical_report["session_reports"]
        == acceptance["session_reports"]
        and technical_report["all_technical_checks_passed"]
        is True,
        "Technical and acceptance evidence agrees."
    )

    protect(technical_path)

    # ------------------------------------------------------
    # Configuration compatibility
    # ------------------------------------------------------

    check(
        config == profile["baseline_configuration"],
        "Personalized configuration preserved."
    )

    check(
        config["detector_version"] == "2.0"
        and config["detector_source"]
        == "50_refined_blink_detector"
        and config["measurement_method"] == "MediaPipe EAR",
        "Refined detector configuration verified."
    )

    check(
        config["validation_status"]
        == "EXPERIMENTAL_BASELINE_APPROVED",
        "Experimental validation status preserved."
    )

    check(
        0 < config["closed_threshold"]
        < config["open_threshold"],
        "EAR threshold ordering verified."
    )

    for key in [
        "open_threshold",
        "closed_threshold"
    ]:

        check(
            approximately_equal(
                config[key],
                calibration[key]
            ),
            f"Personalized {key} verified."
        )

    check(
        approximately_equal(
            config["max_frame_gap_seconds"], 0.2
        )
        and approximately_equal(
            config["max_transition_seconds"], 0.5
        ),
        "Detector timing limits verified."
    )

    check(
        config["camera_backend"] == "DSHOW"
        and config["camera_resolution"] == [640, 480],
        "Camera configuration verified."
    )

    # ------------------------------------------------------
    # Independent verification of all eight statistics
    # ------------------------------------------------------

    check(
        set(baseline_statistics) == set(FEATURES)
        and baseline["feature_count"] == 8,
        "All eight baseline parameters present."
    )

    for name, unit in FEATURES.items():

        data = baseline_statistics[name]

        original_loader.validate_feature(
            name,
            data,
            unit,
            required
        )

        values = [
            session["features"][name]
            for session in sessions
        ]

        check(
            len(data["session_values"]) == required
            and all(
                approximately_equal(a, b)
                for a, b in zip(
                    values,
                    data["session_values"]
                )
            ),
            f"{name}: session values verified."
        )

        expected = {
            "mean": statistics.mean(values),
            "standard_deviation":
                statistics.stdev(values),
            "median": statistics.median(values),
            "minimum": min(values),
            "maximum": max(values)
        }

        check(
            all(
                approximately_equal(
                    data[key], value
                )
                for key, value in expected.items()
            ),
            f"{name}: independent statistics verified."
        )

        check(
            data["zero_variance"]
            == (expected["standard_deviation"] == 0),
            f"{name}: variance status verified."
        )

    # ------------------------------------------------------
    # Recalculate session features from original recordings
    # ------------------------------------------------------

    reports = {
        item["session_id"]: item
        for item in acceptance["session_reports"]
    }

    check(
        len(acceptance["session_reports"]) == required
        and set(reports) == set(baseline["session_ids"]),
        "Session quality report inventory verified."
    )

    for number, session in enumerate(
        sessions, start=1
    ):

        session_id = session["session_id"]

        report = reports[session_id]

        session_dir = (
            participant_dir / "sessions" / session_id
        )

        check(
            session_dir.resolve() == session_dir
            and session_dir.parent
            == participant_dir / "sessions",
            f"Session {number}: directory verified."
        )

        check(
            report["passed"] is True
            and len(report["checks"]) == 38
            and all(report["checks"].values())
            and report["participant_id"] == participant_id,
            f"Session {number}: quality checks verified."
        )

        expected_files = {
            "session_metadata.json",
            "synchronized_frames.csv",
            "blink_events.csv",
            "rejected_events.csv"
        }

        check(
            set(report["source_file_hashes"])
            == expected_files,
            f"Session {number}: file inventory verified."
        )

        for filename, expected_hash in (
            report["source_file_hashes"].items()
        ):

            source_path = session_dir / filename

            check(
                source_path.resolve().parent == session_dir
                and file_hash(source_path) == expected_hash,
                f"Session {number}: {filename} verified."
            )

            protect(source_path)

        events = generation_module.read_csv(
            session_dir / "blink_events.csv"
        )

        frames = generation_module.read_csv(
            session_dir / "synchronized_frames.csv"
        )

        recalculated = (
            generation_module.refined.extract_features(
                events,
                frames,
                config,
                reference_duration
            )
        )

        check(
            all(
                approximately_equal(
                    session["features"][name],
                    recalculated["features"][name]
                )
                for name in FEATURES
            ),
            f"Session {number}: all eight features reproduced."
        )

        observation = session["observation"]

        valid_time = observation[
            "valid_observation_seconds"
        ]

        known_time = observation[
            "known_state_seconds"
        ]

        closed_time = observation[
            "closed_state_seconds"
        ]

        check(
            0 <= closed_time
            <= known_time
            <= valid_time + TOLERANCE
            and known_time > 0
            and valid_time > 0,
            f"Session {number}: observation timing verified."
        )

        minimum_coverage = profile[
            "minimum_time_coverage_percent"
        ]

        check(
            observation["time_coverage_percent"]
            >= minimum_coverage
            and observation["known_state_coverage_percent"]
            >= minimum_coverage,
            f"Session {number}: coverage verified."
        )

        check(
            approximately_equal(
                session["features"]["perclos"],
                100 * closed_time / known_time
            ),
            f"Session {number}: PERCLOS verified."
        )

        check(
            approximately_equal(
                session["features"]["blink_rate"],
                session["blink_candidates"]
                / (valid_time / 60)
            ),
            f"Session {number}: blink rate verified."
        )

        check(
            session["prolonged_closures"] == 0
            and session["features"]["long_closure_count"] == 0,
            f"Session {number}: no prolonged closures."
        )

        check(
            session["valid_frames"]
            == report["valid_frames"]
            and session["blink_candidates"]
            == report["blink_candidates"]
            == recalculated["blink_candidates"],
            f"Session {number}: verified counts preserved."
        )

    # ------------------------------------------------------
    # Consolidated totals
    # ------------------------------------------------------

    total_frames = sum(
        session["valid_frames"]
        for session in sessions
    )

    total_blinks = sum(
        session["blink_candidates"]
        for session in sessions
    )

    total_time = sum(
        session["observation"]["valid_observation_seconds"]
        for session in sessions
    )

    check(
        total_frames
        == baseline["total_valid_frames"]
        == generation["total_valid_frames"],
        "Total valid frame count verified."
    )

    check(
        total_blinks
        == baseline["total_blink_candidates"]
        == generation["total_blink_candidates"],
        "Total blink candidate count verified."
    )

    check(
        approximately_equal(
            total_time,
            baseline["total_valid_observation_seconds"]
        ),
        "Total observation time verified."
    )

    check(
        approximately_equal(
            baseline["pooled_blink_rate"],
            total_blinks / (total_time / 60)
        ),
        "Pooled blink rate verified."
    )

    zero_variance_features = [
        name
        for name, data in baseline_statistics.items()
        if data["zero_variance"]
    ]

    check(
        set(zero_variance_features)
        == set(baseline["zero_variance_features"])
        == set(generation["zero_variance_features"]),
        "Zero-variance feature inventory verified."
    )

    # ------------------------------------------------------
    # CSV verification
    # ------------------------------------------------------

    for file_key, hash_key in [
        (
            "session_features_file",
            "session_features_sha256"
        ),
        (
            "baseline_statistics_file",
            "baseline_statistics_sha256"
        )
    ]:

        csv_path = resolve_project_file(
            generation[file_key]
        )

        check(
            csv_path.parent == output_dir
            and file_hash(csv_path)
            == generation[hash_key],
            f"CSV integrity: {csv_path.name}"
        )

        protect(csv_path)

    # ------------------------------------------------------
    # Experimental limitations
    # ------------------------------------------------------

    check(
        baseline["experimental_baseline"] is True
        and baseline["clinical_validation"] is False
        and baseline["driving_validation"] is False
        and baseline["detection_accuracy_established"] is False
        and baseline["event_level_ground_truth_available"]
        is False,
        "Experimental limitations preserved."
    )

    # ------------------------------------------------------
    # Verify activation evidence on subsequent loads
    # ------------------------------------------------------

    if active:

        activation_path = resolve_project_file(
            profile["baseline_activation_report"]
        )

        activation = load_json(activation_path)

        check(
            activation_path.parent == output_dir
            and file_hash(activation_path)
            == profile["baseline_activation_report_sha256"],
            "Activation report integrity verified."
        )

        check(
            activation["participant_id"] == participant_id
            and activation["baseline_sha256"]
            == file_hash(baseline_path)
            and activation["generation_report_sha256"]
            == file_hash(generation_path)
            and activation["baseline_loading_successful"]
            is True
            and activation["activation_authorized"] is True,
            "Activation evidence verified."
        )

        protect(activation_path)

    check(
        all(
            file_hash(path) == digest
            for path, digest in protected.items()
        ),
        "All protected files unchanged during loading."
    )

    # Same core return structure as Program 54.

    return {
        "participant_id": participant_id,
        "profile": profile,
        "baseline": baseline,
        "statistics": baseline_statistics,
        "configuration": config,
        "baseline_path": str(baseline_path),
        "baseline_sha256": file_hash(baseline_path),
        "zero_variance_features": zero_variance_features,
        "reference_duration_seconds": reference_duration,
        "loader_version": LOADER_VERSION,
        "baseline_version": "2.0",
        "baseline_activated": active,
        "verification_checks": checks,
        "protected_files": protected,
        "generation_path": generation_path
    }


# ==========================================================
# 2. SAFE PROFILE ACTIVATION
# ==========================================================

def activate_baseline(data):

    require(
        data["baseline_activated"] is False,
        "Baseline is already active."
    )

    participant_id = data["participant_id"]

    profile = data["profile"]

    paths = get_participant_paths(participant_id)

    profile_path = paths["profile_path"].resolve()

    baseline_path = Path(data["baseline_path"])

    output_dir = baseline_path.parent

    original_bytes = profile_path.read_bytes()

    require(
        json.loads(original_bytes) == profile,
        "Participant profile changed before activation."
    )

    protected = data["protected_files"]

    require(
        all(
            file_hash(path) == digest
            for path, digest in protected.items()
        ),
        "Protected evidence changed before activation."
    )

    timestamp = timestamp_now()

    # Preserve the exact profile used during generation.

    backup_path = (
        profile_path.parent
        / f"pre_baseline_activation_{timestamp}.json"
    )

    with backup_path.open("xb") as file:

        file.write(original_bytes)

    require(
        backup_path.read_bytes() == original_bytes,
        "Activation profile backup failed."
    )

    report_path = (
        output_dir
        / f"baseline_activation_{timestamp}.json"
    )

    report = {
        "participant_id": participant_id,
        "verified_at": datetime.now().isoformat(),
        "loader_version": LOADER_VERSION,
        "baseline_version": "2.0",
        "baseline_loading_successful": True,
        "baseline_file": str(
            baseline_path.relative_to(PROJECT)
        ),
        "baseline_sha256": data["baseline_sha256"],
        "generation_report_sha256": file_hash(
            data["generation_path"]
        ),
        "feature_count": len(data["statistics"]),
        "session_count": data["baseline"]["session_count"],
        "configuration": data["configuration"],
        "statistics": data["statistics"],
        "zero_variance_features":
            data["zero_variance_features"],
        "verification_checks":
            data["verification_checks"],
        "verification_check_count":
            len(data["verification_checks"]),
        "protected_files_unchanged": True,
        "activation_authorized": True,
        "ready_for_dynamic_runtime_integration": True,
        "live_runtime_verified": False,
        "clinical_validation": False,
        "detection_accuracy_established": False
    }

    save_json(report_path, report)

    updated = dict(profile)

    updated.update({
        "baseline_status": "GENERATED_PROVISIONAL",
        "baseline_file": str(
            baseline_path.relative_to(PROJECT)
        ),
        "baseline_sha256": data["baseline_sha256"],
        "baseline_version": "2.0",
        "baseline_feature_count": 8,
        "baseline_generated_at":
            data["baseline"]["generated_at"],
        "baseline_activated": True,
        "baseline_activated_at":
            datetime.now().isoformat(),
        "baseline_activation_report": str(
            report_path.relative_to(PROJECT)
        ),
        "baseline_activation_report_sha256":
            file_hash(report_path),
        "baseline_activation_profile_backup": str(
            backup_path.relative_to(PROJECT)
        ),
        "baseline_loading_verified": True,
        "live_runtime_verified": False,
        "clinical_validation": False,
        "detection_accuracy_established": False
    })

    # Reuse Program 71's atomic profile update.

    quality_module.update_profile(
        profile_path,
        original_bytes,
        updated
    )

    # Reload the active baseline independently.

    verified = load_personalized_baseline(
        participant_id,
        verbose=False,
        require_active=True
    )

    require(
        verified["baseline_activated"] is True,
        "Post-activation loading failed."
    )

    require(
        all(
            file_hash(path) == digest
            for path, digest in protected.items()
            if path != profile_path
        ),
        "Protected source files changed after activation."
    )

    print("\n===== BASELINE ACTIVATION SUMMARY =====")

    print("Participant:", participant_id)
    print("Baseline version: 2.0")

    print(
        "Independent loading checks:",
        len(data["verification_checks"])
    )

    print(
        "Post-activation loading checks:",
        len(verified["verification_checks"])
    )

    print("Parameters verified: 8/8")

    print(
        "Accepted sessions:",
        verified["baseline"]["session_count"]
    )

    print(
        "Zero variance features:",
        verified["zero_variance_features"]
    )

    print("Original baseline JSON preserved: True")
    print("Original recording files preserved: True")
    print("Calibration preserved: True")
    print("Profile backup verified: True")
    print("Participant profile updated: True")
    print("Independent baseline loading: PASS")
    print("Post-activation loading: PASS")
    print("Baseline activated: True")
    print("Baseline status: GENERATED_PROVISIONAL")
    print("Live V3 runtime verified: False")
    print("Clinical validation: False")
    print("Detection accuracy established: False")

    print("\nActivation report:", report_path)
    print("Profile backup:", backup_path)

    print("=======================================")


# ==========================================================
# 3. MAIN PROGRAM
# ==========================================================

def main():

    participant_id, profile = select_participant()

    print("\n===== PARTICIPANT BASELINE LOADING =====")

    print("Participant:", participant_id)
    print("Loader version:", LOADER_VERSION)
    print("Webcam required: False")

    data = load_personalized_baseline(
        participant_id,
        verbose=True,
        require_active=False
    )

    print("\n===== INDEPENDENT LOADING SUMMARY =====")

    print("Participant:", participant_id)

    print(
        "Verification checks passed:",
        len(data["verification_checks"])
    )

    print("Parameters verified: 8/8")

    print(
        "Accepted sessions:",
        data["baseline"]["session_count"]
    )

    print(
        "Protected files verified:",
        len(data["protected_files"])
    )

    print(
        "Zero variance features:",
        data["zero_variance_features"]
    )

    print("Independent baseline loading: PASS")

    print(
        "Baseline activated:",
        data["baseline_activated"]
    )

    print("Clinical validation: False")

    if data["baseline_activated"]:

        print("Baseline is already active.")
        print("No profile changes required.")
        return

    print(
        "\nActivation makes the experimental baseline "
        "available to the new participant loader."
    )

    print(
        "Existing V3 runtime integration "
        "must still be adapted and tested."
    )

    confirmation = input(
        "\nType ACTIVATE to activate the baseline, "
        "or press Enter to defer: "
    ).strip()

    if confirmation != "ACTIVATE":

        print("Activation deferred.")
        print("Profile updated: False")
        return

    activate_baseline(data)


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
