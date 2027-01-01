
import json
import math
import hashlib
import statistics
import importlib

from pathlib import Path
from datetime import datetime
from copy import deepcopy

ROOT = Path(__file__).resolve().parent.parent

PARTICIPANT = "P002"

PROFILE_DIR = (
    ROOT / "baseline" / "profiles" / PARTICIPANT
)

PROFILE_FILE = PROFILE_DIR / "profile.json"

REPORT_FILE = (
    ROOT / "results" / "Threshold_Compatibility"
    / PARTICIPANT
    / "baseline_compatibility_20261216_001116_203291.json"
)

OUTPUT_DIR = PROFILE_DIR / "generated_baselines"

OUTPUT_FILE = (
    OUTPUT_DIR / "personalized_baseline_v3.json"
)

loader = importlib.import_module(
    "73_participant_baseline_loading"
)

FEATURES = [
    "blink_duration",
    "eye_closing_time",
    "eye_reopening_time",
    "closed_eye_time",
    "long_closure_count",
    "blink_rate",
    "blink_variability",
    "perclos"
]


def require(condition, message):

    if not condition:
        raise RuntimeError(message)


def read_json(path):

    return json.loads(
        path.read_text(encoding="utf-8-sig")
    )


def digest(path):

    return hashlib.sha256(
        Path(path).read_bytes()
    ).hexdigest()


def close(a, b):

    return math.isclose(
        a, b,
        rel_tol=1e-8,
        abs_tol=1e-8
    )


def save_json(path, data):

    with path.open(
        "x", encoding="utf-8"
    ) as file:

        json.dump(
            data,
            file,
            indent=2,
            allow_nan=False
        )


def relative(path):

    return Path(path).relative_to(
        ROOT
    ).as_posix()


def main():

    print("=" * 65)
    print("P002 - COMPATIBLE BASELINE GENERATION")
    print("=" * 65)

    require(
        not OUTPUT_FILE.exists(),
        "V3 baseline already exists. "
        "Existing file will not be overwritten."
    )

    require(
        REPORT_FILE.is_file(),
        "Program 81 report not found."
    )

    # ==============================================
    # 1. PROTECT EXISTING FILES
    # ==============================================

    protected = {}

    for path in (
        ROOT / "baseline" / "profiles"
    ).rglob("*"):

        if path.is_file():
            protected[path] = digest(path)

    for path in (ROOT / "src").glob("*.py"):

        protected[path] = digest(path)

    protected[REPORT_FILE] = digest(REPORT_FILE)

    def verify_integrity():

        require(
            all(
                path.is_file()
                and digest(path) == expected
                for path, expected
                in protected.items()
            ),
            "Protected file integrity failure."
        )

    # ==============================================
    # 2. VERIFY ORIGINAL ACTIVE BASELINE
    # ==============================================

    original = loader.load_personalized_baseline(
        PARTICIPANT,
        verbose=False,
        require_active=True
    )

    profile = read_json(PROFILE_FILE)

    old_baseline = original["baseline"]

    old_config = original["configuration"]

    require(
        original["participant_id"] == PARTICIPANT,
        "Participant mismatch."
    )

    require(
        old_baseline["baseline_version"] == "2.0",
        "Expected original baseline V2."
    )

    require(
        original["baseline_activated"] is True,
        "Original baseline is not active."
    )

    print("Original baseline loading: PASS")
    print("Original baseline version: 2.0")

    # ==============================================
    # 3. VERIFY PROGRAM 81 REPORT
    # ==============================================

    report = read_json(REPORT_FILE)

    require(
        report["participant_id"] == PARTICIPANT
        and report["original_replay_verified"] is True
        and report["original_stored_feature_checks"] == 24
        and report["original_replay_state_mismatches"] == 0
        and report["original_replay_event_checks"] == 15
        and report["original_replay_feature_checks"] == 24
        and report["protected_files_unchanged"] is True,
        "Program 81 verification failed."
    )

    require(
        report["accepted_session_ids"]
        == old_baseline["session_ids"]
        == profile["session_ids"],
        "Accepted session mismatch."
    )

    original_results = [
        item for item in report["results"]
        if item["name"] == "ORIGINAL"
    ]

    require(
        len(original_results) == 1,
        "Original replay result missing."
    )

    original_result = original_results[0]

    require(
        original_result["configuration"] == old_config,
        "Original configuration mismatch."
    )

    for name in FEATURES:

        require(
            math.isclose(
                original_result["statistics"][name]["mean"],
                original["statistics"][name]["mean"],
                rel_tol=1e-5,
                abs_tol=1e-5
            ),
            f"Original baseline mismatch: {name}"
        )

    print("Program 81 report verification: PASS")

    # ==============================================
    # 4. SELECT CANDIDATE 5
    # ==============================================

    candidates = [
        item for item in report["results"]
        if item["name"] == "CANDIDATE_5"
    ]

    require(
        len(candidates) == 1,
        "Candidate 5 not found."
    )

    candidate = candidates[0]

    config = deepcopy(
        candidate["configuration"]
    )

    expected_config = deepcopy(old_config)

    expected_config["open_threshold"] -= 0.04

    require(
        config == expected_config,
        "Unexpected candidate configuration."
    )

    require(
        close(
            config["closed_threshold"],
            old_config["closed_threshold"]
        ),
        "Closed threshold must remain unchanged."
    )

    require(
        0 < config["closed_threshold"]
        < config["open_threshold"],
        "Invalid threshold ordering."
    )

    require(
        candidate["coverage_passes"] == 3
        and candidate["total_prolonged_closures"] == 0,
        "Candidate baseline quality failed."
    )

    sessions = deepcopy(candidate["sessions"])

    require(
        [s["session_id"] for s in sessions]
        == profile["session_ids"],
        "Candidate session inventory mismatch."
    )

    minimum_coverage = profile[
        "minimum_time_coverage_percent"
    ]

    require(
        minimum_coverage == 90.0
        and profile["session_duration_seconds"] == 300,
        "Unexpected observation requirements."
    )

    print("\nSelected configuration: CANDIDATE_5")

    print(
        "Original open threshold:",
        old_config["open_threshold"]
    )

    print(
        "Candidate open threshold:",
        config["open_threshold"]
    )

    print(
        "Closed threshold:",
        config["closed_threshold"]
    )

    # ==============================================
    # 5. VERIFY SESSION QUALITY
    # ==============================================

    for number, session in enumerate(
        sessions, start=1
    ):

        obs = session["observation"]

        require(
            obs["time_coverage_percent"]
            >= minimum_coverage
            and obs["known_state_coverage_percent"]
            >= minimum_coverage,
            f"Session {number}: coverage failed."
        )

        require(
            session["prolonged_closures"] == 0
            and session["features"]["long_closure_count"] == 0,
            f"Session {number}: prolonged closure found."
        )

        require(
            set(session["features"]) == set(FEATURES),
            f"Session {number}: feature inventory mismatch."
        )

        require(
            all(
                math.isfinite(value) and value >= 0
                for value in session["features"].values()
            ),
            f"Session {number}: invalid feature value."
        )

        valid_time = obs["valid_observation_seconds"]
        known_time = obs["known_state_seconds"]
        closed_time = obs["closed_state_seconds"]

        require(
            0 <= closed_time <= known_time
            <= valid_time + 1e-8
            and known_time > 0
            and valid_time > 0,
            "Invalid observation timing."
        )

        require(
            close(
                session["features"]["perclos"],
                100 * closed_time / known_time
            ),
            "PERCLOS verification failed."
        )

        require(
            close(
                session["features"]["blink_rate"],
                session["blink_candidates"]
                / (valid_time / 60)
            ),
            "Blink rate verification failed."
        )

        print(
            f"Session {number}: PASS | "
            f"Known coverage: "
            f"{obs['known_state_coverage_percent']:.2f}%"
        )

    # ==============================================
    # 6. INDEPENDENT STATISTICAL CALCULATION
    # ==============================================

    new_statistics = {}

    for name in FEATURES:

        values = [
            session["features"][name]
            for session in sessions
        ]

        std = statistics.stdev(values)

        calculated = {
            "unit": original["statistics"][name]["unit"],
            "mean": statistics.mean(values),
            "standard_deviation": std,
            "median": statistics.median(values),
            "minimum": min(values),
            "maximum": max(values),
            "session_values": values,
            "sample_count": len(values),
            "zero_variance": std == 0
        }

        reference = candidate["statistics"][name]

        for key in [
            "mean",
            "standard_deviation",
            "median",
            "minimum",
            "maximum"
        ]:

            require(
                close(
                    calculated[key],
                    reference[key]
                ),
                f"Statistic mismatch: {name}/{key}"
            )

        new_statistics[name] = calculated

    print("\nIndependent statistical checks: 40/40 PASS")

    # Count valid frames directly from original recordings.
    import csv

    total_frames = 0

    for session in sessions:

        frame_file = (
            PROFILE_DIR / "sessions"
            / session["session_id"]
            / "synchronized_frames.csv"
        )

        require(
            frame_file.is_file(),
            f"Frame recording missing: {frame_file}"
        )

        with frame_file.open(
            newline="", encoding="utf-8-sig"
        ) as frame_stream:

            valid_count = sum(
                1 for row in csv.DictReader(frame_stream)
                if row["valid_measurement"] == "1"
                and row["face_count"] == "1"
            )

        require(
            valid_count > 0,
            "No valid frames found."
        )

        total_frames += valid_count

        print(
            f"Session {session['session_id']}: "
            f"{valid_count} valid frames"
        )

    require(
        total_frames == old_baseline["total_valid_frames"],
        "Original valid frame count mismatch."
    )

    print("Valid frame count verification: PASS")

    total_blinks = sum(
        s["blink_candidates"] for s in sessions
    )

    total_time = sum(
        s["observation"]["valid_observation_seconds"]
        for s in sessions
    )

    zero_variance = [
        name for name, item
        in new_statistics.items()
        if item["zero_variance"]
    ]

    # ==============================================
    # 7. CREATE NEW BASELINE ARTIFACT
    # ==============================================

    generated_at = datetime.now().isoformat()

    config["configuration"] = (
        "CANDIDATE_5_REPLAY_COMPATIBLE"
    )

    config["validation_status"] = (
        "OFFLINE_REPLAY_VERIFIED_PENDING_LIVE_VALIDATION"
    )

    new_baseline = {
        "participant_id": PARTICIPANT,
        "baseline_version": "3.0",
        "baseline_status": "PROVISIONAL",
        "activation_status":
            "PENDING_INDEPENDENT_LOADING_VERIFICATION",
        "generated_at": generated_at,

        "calibration_session_id":
            profile["calibration_session_id"],

        "configuration": config,

        "session_ids": profile["session_ids"],
        "session_count": len(sessions),
        "session_duration_seconds": 300,
        "minimum_time_coverage_percent": 90.0,

        "feature_count": len(FEATURES),

        "baseline_statistics": new_statistics,
        "session_features": sessions,

        "total_valid_frames": total_frames,
        "total_blink_candidates": total_blinks,
        "total_valid_observation_seconds": total_time,

        "pooled_blink_rate":
            total_blinks / (total_time / 60),

        "total_complete_events":
            candidate["total_complete_events"],

        "total_rejected_events":
            candidate["total_rejected_events"],

        "pooled_rejection_percent":
            candidate["pooled_rejection_percent"],

        "minimum_known_state_coverage":
            candidate["minimum_known_coverage"],

        "zero_variance_features": zero_variance,

        "feature_definitions":
            old_baseline.get("feature_definitions", {}),

        "statistical_method":
            "Equal session weighting; sample standard deviation",

        "quality_report":
            old_baseline["quality_report"],

        "quality_report_sha256":
            old_baseline["quality_report_sha256"],

        "version_history": {
            "previous_baseline_version": "2.0",

            "previous_baseline_file":
                relative(original["baseline_path"]),

            "previous_baseline_sha256":
                original["baseline_sha256"],

            "generation_method":
                "OFFLINE_EAR_THRESHOLD_REPLAY",

            "selected_candidate": "CANDIDATE_5",

            "compatibility_report":
                relative(REPORT_FILE),

            "compatibility_report_sha256":
                digest(REPORT_FILE),

            "original_configuration": old_config,

            "original_recordings_reused": True,
            "new_recordings_collected": False,

            "original_calibration_modified": False,
            "runtime_open_threshold_changed": True,
            "runtime_closed_threshold_changed": False,

            "original_replay_verified": True
        },

        "experimental_baseline": True,
        "baseline_activated": False,
        "independent_loading_verified": False,
        "live_runtime_verified": False,

        "clinical_validation": False,
        "driving_validation": False,
        "detection_accuracy_established": False,
        "event_level_ground_truth_available": False,

        "limitations": [
            "Derived from previously recorded EAR measurements.",
            "Candidate selected using existing live recording.",
            "Independent replay verification still required.",
            "One additional unverified prolonged closure "
            "was detected in previous live replay.",
            "Controlled live validation remains pending.",
            "Timing estimates are limited by camera sampling.",
            "PERCLOS is an EAR-based closure proxy."
        ]
    }

    verify_integrity()

    save_json(OUTPUT_FILE, new_baseline)

    require(
        read_json(OUTPUT_FILE) == new_baseline,
        "New baseline serialization failed."
    )

    # ==============================================
    # 8. SAVE GENERATION REPORT
    # ==============================================

    stamp = datetime.now().strftime(
        "%Y%m%d_%H%M%S_%f"
    )

    generation_report = {
        "participant_id": PARTICIPANT,
        "generated_at": generated_at,
        "baseline_version": "3.0",
        "selected_candidate": "CANDIDATE_5",

        "baseline_file": relative(OUTPUT_FILE),
        "baseline_sha256": digest(OUTPUT_FILE),

        "source_compatibility_report":
            relative(REPORT_FILE),

        "source_compatibility_sha256":
            digest(REPORT_FILE),

        "original_baseline_sha256":
            original["baseline_sha256"],

        "configuration": config,
        "session_count": len(sessions),
        "feature_count": len(new_statistics),
        "statistical_checks_passed": 40,

        "protected_source_files": {
            relative(path): expected
            for path, expected in protected.items()
        },

        "protected_files_unchanged": True,
        "baseline_activated": False,
        "profile_modified": False,
        "clinical_validation": False,
        "live_validation_pending": True
    }

    report_path = (
        OUTPUT_DIR
        / f"compatible_baseline_generation_{stamp}.json"
    )

    save_json(report_path, generation_report)

    verify_integrity()

    # ==============================================
    # 9. FINAL SUMMARY
    # ==============================================

    print("\n" + "=" * 65)
    print("COMPATIBLE BASELINE STATISTICS")
    print("=" * 65)

    print(
        f"{'PARAMETER':25s}"
        f"{'MEAN':>14s}"
        f"{'STD DEV':>14s}"
    )

    for name, item in new_statistics.items():

        print(
            f"{name:25s}"
            f"{item['mean']:14.6f}"
            f"{item['standard_deviation']:14.6f}"
        )

    print("\n===== FINAL GENERATION SUMMARY =====")

    print("Participant:", PARTICIPANT)
    print("New baseline version: 3.0")
    print("Selected candidate: CANDIDATE_5")
    print("Accepted sessions:", len(sessions))
    print("Parameters:", len(new_statistics))
    print("Valid frames:", total_frames)
    print("Blink candidates:", total_blinks)
    print("Rejected events:", candidate["total_rejected_events"])

    print(
        "Pooled rejection rate:",
        round(candidate["pooled_rejection_percent"], 2)
    )

    print("Zero variance features:", zero_variance)

    print("Independent statistical checks: 40/40")
    print("Protected files verified:", len(protected))
    print("Protected files unchanged: True")

    print("Original V2 baseline preserved: True")
    print("Original calibration preserved: True")
    print("Participant profile modified: False")
    print("New baseline activated: False")
    print("Webcam opened: False")

    print("\nNew baseline:", OUTPUT_FILE)
    print("Generation report:", report_path)

    print("\nCOMPATIBLE BASELINE V3 GENERATED")
    print("INDEPENDENT LOADING VERIFICATION PENDING")


if __name__ == "__main__":

    main()
