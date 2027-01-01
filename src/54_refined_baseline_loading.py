import json
import math
import hashlib
import importlib

from pathlib import Path
from datetime import datetime


# ==========================================================
# 1. PROJECT CONFIGURATION
# ==========================================================

PROJECT = Path(__file__).resolve().parents[1]

RESULTS = PROJECT / "results"

PARTICIPANT_ID = "P001"

PROFILE_DIR = (
    PROJECT / "baseline" / "profiles" / PARTICIPANT_ID
)

PROFILE_FILE = PROFILE_DIR / "profile.json"

V1_FILE = PROFILE_DIR / "personalized_baseline.json"

V2_FILE = PROFILE_DIR / "personalized_baseline_v2.json"

GENERATION_REPORT = (
    RESULTS
    / "refined_baseline_generation_P001_20261210_155008_819244.json"
)

REPLAY_REPORT = (
    RESULTS
    / "baseline_detector_replay_P001_20261210_154527_416054.json"
)

DETECTOR_FILE = (
    PROJECT / "src" / "50_refined_blink_detector.py"
)

LOADER_VERSION = "2.0"

original_loader = importlib.import_module(
    "38_baseline_loading"
)

FEATURES = original_loader.EXPECTED_FEATURES

TOLERANCE = 0.00000001


# ==========================================================
# 2. HELPER FUNCTIONS
# ==========================================================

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


def save_json(path, data):

    content = json.dumps(
        data,
        indent=4,
        allow_nan=False
    )

    with path.open("x", encoding="utf-8") as file:

        file.write(content)


# ==========================================================
# 3. REUSABLE REFINED BASELINE LOADER
# ==========================================================

def load_personalized_baseline(
    participant_id=PARTICIPANT_ID,
    verbose=True
):

    require(
        participant_id == PARTICIPANT_ID,
        "This experimental baseline belongs to P001."
    )

    checks = []

    def check(condition, message):

        require(condition, message)

        checks.append(message)

        if verbose:

            print(f"[PASS] {message}")

    # ------------------------------------------------------
    # Verify original baseline and participant profile
    # ------------------------------------------------------

    original_data = (
        original_loader.load_personalized_baseline(
            participant_id,
            verbose=False
        )
    )

    profile = original_data["profile"]

    original = original_data["baseline"]

    baseline = load_json(V2_FILE)

    generation = load_json(GENERATION_REPORT)

    replay = load_json(REPLAY_REPORT)

    history = baseline["version_history"]

    check(
        profile["consent_confirmed"] is True,
        "Participant consent verified."
    )

    check(
        baseline["participant_id"] == participant_id,
        "Refined baseline participant verified."
    )

    check(
        baseline["baseline_version"] == "2.0",
        "Baseline version 2.0 verified."
    )

    check(
        baseline["baseline_status"] == "PROVISIONAL",
        "Provisional baseline status verified."
    )

    check(
        baseline["activation_status"]
        == "PENDING_INDEPENDENT_LOADING_VERIFICATION",
        "Candidate baseline activation state verified."
    )

    check(
        Path(original_data["baseline_path"]).resolve()
        == V1_FILE.resolve(),
        "Original baseline remains active."
    )

    # ------------------------------------------------------
    # Verify generation report
    # ------------------------------------------------------

    check(
        generation["participant_id"] == participant_id
        and generation["baseline_generation_successful"]
        is True,
        "Generation report verified."
    )

    check(
        generation["refined_baseline_version"] == "2.0"
        and generation["baseline_activated"] is False,
        "Generation version and activation verified."
    )

    check(
        file_hash(V2_FILE)
        == generation["refined_baseline_sha256"],
        "Refined baseline file integrity verified."
    )

    check(
        generation["protected_files_unchanged"] is True,
        "Generation integrity checks verified."
    )

    # Recheck protected files against generation hashes.

    for filename, unchanged in (
        generation["file_integrity"].items()
    ):

        check(
            unchanged is True,
            f"Generation protection recorded: "
            f"{Path(filename).name}"
        )

    # ------------------------------------------------------
    # Verify version history
    # ------------------------------------------------------

    check(
        history["previous_baseline_version"] == "1.0",
        "Original baseline version history verified."
    )

    check(
        file_hash(V1_FILE)
        == history["previous_baseline_sha256"],
        "Original baseline integrity verified."
    )

    check(
        file_hash(REPLAY_REPORT)
        == history["replay_report_sha256"]
        == generation["replay_report_sha256"],
        "Replay report integrity verified."
    )

    check(
        replay["technical_checks_passed"] is True,
        "Replay technical checks verified."
    )

    check(
        file_hash(DETECTOR_FILE)
        == history["refined_detector_sha256"],
        "Refined detector source integrity verified."
    )

    check(
        history["original_recordings_reused"] is True
        and history["new_recordings_collected"] is False,
        "Original recording provenance verified."
    )

    # ------------------------------------------------------
    # Verify sessions and calibration
    # ------------------------------------------------------

    check(
        baseline["session_ids"]
        == original["session_ids"]
        == profile["session_ids"],
        "Baseline session identities verified."
    )

    check(
        baseline["session_count"] == 3
        and baseline["session_count"]
        == profile["completed_sessions"],
        "Three baseline sessions verified."
    )

    check(
        baseline["session_duration_seconds"]
        == original["session_duration_seconds"]
        == 300,
        "Reference observation duration verified."
    )

    check(
        baseline["calibration_session_id"]
        == original["calibration_session_id"]
        == profile["calibration_session_id"],
        "Calibration identity verified."
    )

    check(
        baseline["quality_report"]
        == original["quality_report"],
        "Original recording quality report verified."
    )

    # ------------------------------------------------------
    # Verify refined detector configuration
    # ------------------------------------------------------

    config = baseline["configuration"]

    old_config = original["configuration"]

    check(
        config["detector_version"]
        == "50_refined_blink_detector",
        "Refined detector version verified."
    )

    check(
        config["validation_status"]
        == "PROVISIONAL_OFFLINE_REPLAY_VERIFIED",
        "Offline replay validation status verified."
    )

    unchanged_settings = [
        "configuration",
        "open_threshold",
        "closed_threshold",
        "max_transition_seconds",
        "max_frame_gap_seconds",
        "camera_backend",
        "camera_resolution",
        "measurement_method"
    ]

    for key in unchanged_settings:

        check(
            config[key] == old_config[key],
            f"Configuration preserved: {key}"
        )

    check(
        0 < config["closed_threshold"]
        < config["open_threshold"],
        "EAR threshold ordering verified."
    )

    # ------------------------------------------------------
    # Verify all eight parameters
    # ------------------------------------------------------

    baseline_statistics = baseline[
        "baseline_statistics"
    ]

    sessions = baseline["session_features"]

    check(
        set(baseline_statistics) == set(FEATURES)
        and baseline["feature_count"] == 8,
        "All eight baseline parameters present."
    )

    check(
        len(sessions) == 3
        and [
            session["session_id"]
            for session in sessions
        ] == baseline["session_ids"],
        "Session feature identities verified."
    )

    for name, unit in FEATURES.items():

        data = baseline_statistics[name]

        # Independently recalculate and validate
        # mean, SD, median, minimum and maximum.

        original_loader.validate_feature(
            name,
            data,
            unit,
            baseline["session_count"]
        )

        session_values = [
            session["features"][name]
            for session in sessions
        ]

        check(
            all(
                approximately_equal(a, b)
                for a, b in zip(
                    session_values,
                    data["session_values"]
                )
            ),
            f"{name}: session statistics verified."
        )

        check(
            data == generation["statistics"][name],
            f"{name}: generation statistics verified."
        )

    # ------------------------------------------------------
    # Verify observation quality
    # ------------------------------------------------------

    for session in sessions:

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
            <= valid_time + TOLERANCE,
            f"Session {session['session_number']}: "
            "observation timing verified."
        )

        check(
            observation["time_coverage_percent"]
            >= profile["minimum_time_coverage_percent"],
            f"Session {session['session_number']}: "
            "valid coverage verified."
        )

        check(
            observation["known_state_coverage_percent"]
            >= profile["minimum_time_coverage_percent"],
            f"Session {session['session_number']}: "
            "known-state coverage verified."
        )

        check(
            approximately_equal(
                session["features"]["perclos"],
                100 * closed_time / known_time
            ),
            f"Session {session['session_number']}: "
            "PERCLOS calculation verified."
        )

        check(
            session["prolonged_closures"] == 0
            and session["features"]["long_closure_count"] == 0,
            f"Session {session['session_number']}: "
            "no prolonged baseline closures."
        )

        check(
            approximately_equal(
                session["features"]["blink_rate"],
                session["blink_candidates"]
                / (valid_time / 60)
            ),
            f"Session {session['session_number']}: "
            "blink rate verified."
        )

    # ------------------------------------------------------
    # Verify consolidated totals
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
        == 27175,
        "Total valid frame count verified."
    )

    check(
        total_blinks
        == baseline["total_blink_candidates"]
        == 211,
        "Total refined blink count verified."
    )

    check(
        approximately_equal(
            total_time,
            baseline["total_valid_observation_seconds"]
        ),
        "Total valid observation time verified."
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
        == {"long_closure_count"},
        "Zero-variance parameter verified."
    )

    check(
        baseline["clinical_validation"] is False
        and baseline["driving_validation"] is False
        and baseline["event_level_ground_truth_available"]
        is False,
        "Experimental validation limitations preserved."
    )

    # ------------------------------------------------------
    # Return runtime-compatible baseline structure
    # ------------------------------------------------------

    return {

        "participant_id": participant_id,

        "profile": profile,

        "baseline": baseline,

        "statistics": baseline_statistics,

        "configuration": config,

        "baseline_path": str(V2_FILE),

        "baseline_sha256": file_hash(V2_FILE),

        "zero_variance_features": zero_variance_features,

        "reference_duration_seconds":
            baseline["session_duration_seconds"],

        "loader_version": LOADER_VERSION,

        "baseline_version": "2.0",

        "baseline_activated": False,

        "verification_checks": checks
    }


# ==========================================================
# 4. MAIN VERIFICATION PROGRAM
# ==========================================================

def main():

    print("=" * 65)

    print("REFINED PERSONALIZED BASELINE LOADING")

    print("=" * 65)

    print("Participant:", PARTICIPANT_ID)

    print("Loader version:", LOADER_VERSION)

    print("Baseline version: 2.0")

    print("Webcam required: No\n")

    profile = load_json(PROFILE_FILE)

    original = load_json(V1_FILE)

    quality_path = (
        PROJECT / original["quality_report"]
    )

    quality = load_json(quality_path)

    protected_files = [

        PROFILE_FILE,

        V1_FILE,

        V2_FILE,

        GENERATION_REPORT,

        REPLAY_REPORT,

        DETECTOR_FILE,

        quality_path,

        PROJECT / profile["calibration_file"],

        PROJECT / "src" / "38_baseline_loading.py",

        PROJECT / "src" / "53_refined_baseline_generation.py"
    ]

    # Verify original recording hashes using
    # the accepted baseline quality report.

    print("--- ORIGINAL RECORDING INTEGRITY ---")

    for session in quality["session_reports"]:

        for filename, expected_hash in (
            session["source_file_hashes"].items()
        ):

            path = Path(filename)

            if not path.is_absolute():

                if len(path.parts) == 1:

                    path = PROJECT / "logs" / path

                else:

                    path = PROJECT / path

            require(
                file_hash(path) == expected_hash,
                f"Original recording changed: {path}"
            )

            protected_files.append(path)

            print(f"[PASS] {path.name}")

    protected_files = list(
        dict.fromkeys(
            path.resolve()
            for path in protected_files
        )
    )

    before_hashes = {

        str(path): file_hash(path)

        for path in protected_files
    }

    print("\n--- INDEPENDENT BASELINE VERIFICATION ---")

    data = load_personalized_baseline(
        PARTICIPANT_ID,
        verbose=True
    )

    print("\n--- REFINED BASELINE REFERENCE VALUES ---")

    original_loader.display_baseline(data)

    # Verify that loading did not modify anything.

    integrity = {

        str(path): (
            before_hashes[str(path)]
            == file_hash(path)
        )

        for path in protected_files
    }

    require(
        all(integrity.values()),
        "Protected files changed during verification."
    )

    timestamp = datetime.now().strftime(
        "%Y%m%d_%H%M%S_%f"
    )

    report_path = (
        RESULTS
        / f"refined_baseline_loading_P001_{timestamp}.json"
    )

    report = {

        "participant_id": PARTICIPANT_ID,

        "verified_at": datetime.now().isoformat(),

        "loader_version": LOADER_VERSION,

        "baseline_version": "2.0",

        "baseline_loading_successful": True,

        "baseline_file": str(
            V2_FILE.relative_to(PROJECT)
        ),

        "baseline_sha256": data["baseline_sha256"],

        "detector_sha256": file_hash(DETECTOR_FILE),

        "feature_count": len(data["statistics"]),

        "session_count": data["baseline"]["session_count"],

        "reference_duration_seconds":
            data["reference_duration_seconds"],

        "configuration": data["configuration"],

        "statistics": data["statistics"],

        "zero_variance_features":
            data["zero_variance_features"],

        "verification_checks":
            data["verification_checks"],

        "verification_check_count":
            len(data["verification_checks"]),

        "protected_files_unchanged": True,

        "file_integrity": integrity,

        "original_baseline_modified": False,

        "refined_baseline_modified": False,

        "profile_modified": False,

        "calibration_modified": False,

        "baseline_activated": False,

        "ready_for_refined_runtime_integration": True,

        "clinical_validation": False,

        "driving_validation": False
    }

    save_json(report_path, report)

    print("\n" + "=" * 65)

    print("FINAL VERIFICATION SUMMARY")

    print("=" * 65)

    print(
        "Loader verification checks passed:",
        len(data["verification_checks"])
    )

    print("Baseline sessions: 3/3")

    print("Parameters verified: 8/8")

    print("Protected files unchanged: True")

    print("Original baseline modified: No")

    print("Refined baseline modified: No")

    print("Participant profile modified: No")

    print("Calibration modified: No")

    print("Baseline V2 activated: No")

    print("Webcam opened: No")

    print("\nVerification report:", report_path)

    print(
        "\nREFINED BASELINE LOADING COMPLETED SUCCESSFULLY"
    )

    print(
        "NEXT STEP: Refined detector and baseline "
        "real-time integration."
    )


if __name__ == "__main__":

    main()

#python -m py_compile src/54_refined_baseline_loading.py
#python src/54_refined_baseline_loading.py