
import argparse
import json
import math
import statistics
import importlib

from pathlib import Path
from datetime import datetime
from copy import deepcopy


ROOT = Path(__file__).resolve().parent.parent

manager = importlib.import_module(
    "89_generalized_baseline_manager"
)

compatibility = importlib.import_module(
    "94_generalized_baseline_compatibility"
)

FEATURES = compatibility.FEATURES

require = compatibility.require
read_json = compatibility.read_json
digest = compatibility.digest
resolve_path = compatibility.resolve_path


def close(a, b, tolerance=1e-8):

    return math.isclose(
        a, b,
        rel_tol=tolerance,
        abs_tol=tolerance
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

    return Path(path).resolve().relative_to(
        ROOT
    ).as_posix()


def verify_report(data, report_path, protected):

    report = read_json(report_path)

    require(
        report["participant_id"]
        == data["participant_id"],
        "Participant identity mismatch."
    )

    require(
        report["status"]
        == "CANDIDATE_COMPATIBILITY_PASSED",
        "Compatibility verification failed."
    )

    require(
        report["original_baseline_sha256"]
        == data["baseline_sha256"],
        "Original baseline hash mismatch."
    )

    require(
        report["original_configuration"]
        == data["configuration"],
        "Original configuration mismatch."
    )

    require(
        report["protected_files_unchanged"] is True
        and report["thresholds_activated"] is False
        and report["profile_modified"] is False,
        "Compatibility integrity failure."
    )

    for path_key, hash_key in [
        (
            "optimization_report",
            "optimization_report_sha256"
        ),
        (
            "acceptance_report",
            "acceptance_report_sha256"
        )
    ]:

        path = resolve_path(report[path_key])

        require(
            path.is_file()
            and digest(path) == report[hash_key],
            f"Source report integrity failure: {path}"
        )

        protected[path] = digest(path)

    session_ids = data["baseline"]["session_ids"]

    require(
        report["accepted_session_ids"]
        == session_ids
        == data["profile"]["session_ids"],
        "Accepted session inventory mismatch."
    )

    checks = report["original_verification"]

    require(
        checks["original_replay_verified"] is True
        and checks["state_mismatches"] == 0
        and checks["stored_feature_checks"]
        == len(session_ids) * len(FEATURES)
        and checks["replay_feature_checks"]
        == len(session_ids) * len(FEATURES)
        and checks["event_count_checks"]
        == len(session_ids) * 5
        and checks["statistical_checks"]
        == len(FEATURES) * 5,
        "Original replay verification incomplete."
    )

    optimization_path = resolve_path(
        report["optimization_report"]
    )

    optimization, selected = (
        compatibility.load_optimization_report(
            data["participant_id"],
            optimization_path,
            data
        )
    )

    require(
        selected is not None,
        "No optimized candidate available."
    )

    for path_key in [
        "frame_file",
        "recording_summary"
    ]:

        path = resolve_path(
            optimization[path_key]
        )

        protected[path] = digest(path)

    candidate = report["selected_candidate"]

    require(
        candidate["name"] == selected["name"]
        and candidate["configuration"]
        == selected["configuration"],
        "Selected candidate mismatch."
    )

    recordings, acceptance_path = (
        compatibility.load_recordings(data)
    )

    require(
        acceptance_path.resolve()
        == resolve_path(report["acceptance_report"]),
        "Acceptance report mismatch."
    )

    original_checks = compatibility.verify_original(
        data,
        recordings
    )

    require(
        original_checks == checks,
        "Original verification reproduction failed."
    )

    reproduced = compatibility.evaluate_candidate(
        data,
        recordings,
        selected
    )

    require(
        reproduced == candidate,
        "Candidate replay reproduction failed."
    )

    print("Compatibility report verification: PASS")
    print("Candidate replay reproduction: PASS")

    return report, reproduced


def verify_sessions(data, candidate):

    sessions = candidate["sessions"]

    require(
        [item["session_id"] for item in sessions]
        == data["baseline"]["session_ids"],
        "Candidate session inventory mismatch."
    )

    require(
        candidate["coverage_passes"] == len(sessions)
        and candidate["total_prolonged_closures"] == 0,
        "Candidate session quality failed."
    )

    minimum_coverage = float(
        data["profile"]["minimum_time_coverage_percent"]
    )

    for number, session in enumerate(
        sessions, start=1
    ):

        features = session["features"]
        observation = session["observation"]

        require(
            observation["time_coverage_percent"]
            >= minimum_coverage
            and observation["known_state_coverage_percent"]
            >= minimum_coverage,
            f"Session {number}: coverage failed."
        )

        require(
            set(features) == set(FEATURES)
            and all(
                math.isfinite(value)
                and value >= 0
                for value in features.values()
            ),
            f"Session {number}: invalid features."
        )

        require(
            session["prolonged_closures"] == 0
            and features["long_closure_count"] == 0
            and session["blink_candidates"] >= 2,
            f"Session {number}: event quality failed."
        )

        valid_time = observation[
            "valid_observation_seconds"
        ]

        known_time = observation[
            "known_state_seconds"
        ]

        closed_time = observation[
            "closed_state_seconds"
        ]

        require(
            0 <= closed_time <= known_time
            <= valid_time + 1e-8
            and known_time > 0
            and valid_time > 0,
            "Invalid observation timing."
        )

        require(
            close(
                features["perclos"],
                100 * closed_time / known_time
            ),
            "PERCLOS verification failed."
        )

        require(
            close(
                features["blink_rate"],
                session["blink_candidates"]
                / (valid_time / 60)
            ),
            "Blink rate verification failed."
        )

        print(
            f"Session {number}: PASS | "
            f"Known coverage: "
            f"{observation['known_state_coverage_percent']:.4f}%"
        )

    return sessions


def calculate_statistics(data, candidate, sessions):

    new_statistics = {}

    checks = 0

    for name in FEATURES:

        values = [
            session["features"][name]
            for session in sessions
        ]

        std = statistics.stdev(values)

        calculated = {
            "unit": data["statistics"][name]["unit"],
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

            checks += 1

        new_statistics[name] = calculated

    print(
        "Independent statistical checks:",
        f"{checks}/{len(FEATURES) * 5} PASS"
    )

    return new_statistics, checks


def build_baseline(
    data,
    report_path,
    candidate,
    sessions,
    new_statistics
):

    old = data["baseline"]

    config = deepcopy(
        candidate["configuration"]
    )

    config["configuration"] = (
        "GENERALIZED_REPLAY_COMPATIBLE"
    )

    config["validation_status"] = (
        "OFFLINE_REPLAY_VERIFIED_PENDING_LIVE_VALIDATION"
    )

    total_frames = sum(
        session["valid_frames"]
        for session in sessions
    )

    require(
        total_frames == old["total_valid_frames"]
        == candidate["total_valid_frames"],
        "Valid frame count mismatch."
    )

    total_blinks = sum(
        session["blink_candidates"]
        for session in sessions
    )

    total_time = sum(
        session["observation"][
            "valid_observation_seconds"
        ]
        for session in sessions
    )

    require(
        total_time > 0
        and total_blinks
        == candidate["total_blink_candidates"],
        "Invalid aggregate measurements."
    )

    zero_variance = [
        name
        for name, item in new_statistics.items()
        if item["zero_variance"]
    ]

    return {
        "participant_id": data["participant_id"],
        "baseline_version": "3.0",
        "baseline_status": "PROVISIONAL",

        "activation_status":
            "PENDING_INDEPENDENT_LOADING_VERIFICATION",

        "generated_at":
            datetime.now().isoformat(),

        "calibration_session_id":
            data["profile"]["calibration_session_id"],

        "configuration": config,

        "session_ids": old["session_ids"],
        "session_count": len(sessions),

        "session_duration_seconds":
            old["session_duration_seconds"],

        "minimum_time_coverage_percent":
            data["profile"][
                "minimum_time_coverage_percent"
            ],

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
            old.get("feature_definitions", {}),

        "statistical_method":
            "Equal session weighting; sample standard deviation",

        "quality_report":
            old["quality_report"],

        "quality_report_sha256":
            old["quality_report_sha256"],

        "version_history": {
            "previous_baseline_version":
                data["baseline_version"],

            "previous_baseline_file":
                relative(data["baseline_path"]),

            "previous_baseline_sha256":
                data["baseline_sha256"],

            "generation_method":
                "GENERALIZED_OFFLINE_EAR_THRESHOLD_REPLAY",

            "selected_candidate":
                candidate["name"],

            "compatibility_report":
                relative(report_path),

            "compatibility_report_sha256":
                digest(report_path),

            "original_configuration":
                data["configuration"],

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
            "Derived from existing EAR recordings.",
            "Threshold selection is coverage-based.",
            "Independent loading verification required.",
            "Controlled live validation required.",
            "Timing estimates depend on camera sampling.",
            "PERCLOS is an EAR-based closure proxy."
        ]
    }


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--participant",
        required=True
    )

    parser.add_argument(
        "--report",
        required=True
    )

    args = parser.parse_args()

    participant_id = (
        args.participant.strip().upper()
    )

    report_path = resolve_path(args.report)

    print("=" * 70)
    print("GENERALIZED BASELINE GENERATION")
    print("=" * 70)

    protected = manager.protected_snapshot()

    protected[report_path] = digest(report_path)

    try:

        data = manager.load_baseline(
            participant_id,
            selection="active"
        )

        require(
            data["baseline_version"] == "2.0"
            and data["baseline_activated"] is True,
            "Active standard V2 baseline required."
        )

        require(
            float(data["reference_duration_seconds"])
            == 300
            and float(
                data["profile"][
                    "minimum_time_coverage_percent"
                ]
            ) == 90,
            "Unsupported observation configuration."
        )

        report, candidate = verify_report(
            data,
            report_path,
            protected
        )

        sessions = verify_sessions(
            data,
            candidate
        )

        new_statistics, checks = (
            calculate_statistics(
                data,
                candidate,
                sessions
            )
        )

        new_baseline = build_baseline(
            data,
            report_path,
            candidate,
            sessions,
            new_statistics
        )

    finally:

        manager.verify_protected(protected)

    output_dir = (
        ROOT / "baseline" / "profiles"
        / participant_id
        / "experimental_baselines"
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    stamp = datetime.now().strftime(
        "%Y%m%d_%H%M%S_%f"
    )

    baseline_path = (
        output_dir
        / f"personalized_baseline_v3_{stamp}.json"
    )

    generation_path = (
        output_dir
        / f"generation_report_{stamp}.json"
    )

    created = []

    try:

        save_json(
            baseline_path,
            new_baseline
        )

        created.append(baseline_path)

        require(
            read_json(baseline_path)
            == new_baseline,
            "Baseline serialization failed."
        )

        generation_report = {
            "participant_id": participant_id,

            "generated_at":
                new_baseline["generated_at"],

            "baseline_version": "3.0",

            "baseline_file":
                relative(baseline_path),

            "baseline_sha256":
                digest(baseline_path),

            "source_compatibility_report":
                relative(report_path),

            "source_compatibility_sha256":
                digest(report_path),

            "original_baseline_sha256":
                data["baseline_sha256"],

            "selected_candidate":
                candidate["name"],

            "configuration":
                new_baseline["configuration"],

            "session_count": len(sessions),
            "feature_count": len(FEATURES),
            "statistical_checks_passed": checks,

            "protected_source_files": {
                relative(path): expected
                for path, expected in protected.items()
            },

            "protected_files_unchanged": True,
            "baseline_activated": False,
            "profile_modified": False,
            "independent_verification_pending": True,
            "live_validation_pending": True,
            "clinical_validation": False
        }

        save_json(
            generation_path,
            generation_report
        )

        created.append(generation_path)

        require(
            read_json(generation_path)
            == generation_report,
            "Generation report serialization failed."
        )

        manager.verify_protected(protected)

    except Exception:

        for path in created:
            path.unlink(missing_ok=True)

        raise

    print("\n--- GENERATED BASELINE STATISTICS ---")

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

    print("\n--- FINAL GENERATION SUMMARY ---")
    print("Participant:", participant_id)
    print("Baseline version: 3.0")
    print("Accepted sessions:", len(sessions))
    print("Features:", len(FEATURES))

    print(
        "Valid frames:",
        new_baseline["total_valid_frames"]
    )

    print(
        "Blink candidates:",
        new_baseline["total_blink_candidates"]
    )

    print(
        "Zero variance features:",
        new_baseline["zero_variance_features"]
    )

    print(
        "Independent statistical checks:",
        f"{checks}/{len(FEATURES) * 5}"
    )

    print("Protected files verified:", len(protected))
    print("Protected files unchanged: YES")
    print("Existing baselines preserved: YES")
    print("Original calibration preserved: YES")
    print("Profile modified: NO")
    print("New baseline activated: NO")
    print("Webcam opened: NO")

    print("\nNew baseline:", baseline_path)
    print("Generation report:", generation_path)

    print("\nGENERALIZED BASELINE GENERATED")
    print("INDEPENDENT VERIFICATION PENDING")


if __name__ == "__main__":
    main()
