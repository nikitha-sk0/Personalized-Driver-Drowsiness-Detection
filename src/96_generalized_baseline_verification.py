
import argparse
import json
import math
import statistics
import importlib

from pathlib import Path
from datetime import datetime
from contextlib import contextmanager
from copy import deepcopy


ROOT = Path(__file__).resolve().parent.parent

RESULTS = ROOT / "results" / "Generalized_Verification"

manager = importlib.import_module(
    "89_generalized_baseline_manager"
)

compatibility = importlib.import_module(
    "94_generalized_baseline_compatibility"
)

independent = importlib.import_module(
    "83_compatible_baseline_verification"
)

deviation = importlib.import_module(
    "39_deviation_engine"
)

participant_manager = importlib.import_module(
    "participant_manager"
)

FEATURES = compatibility.FEATURES

require = compatibility.require
read_json = compatibility.read_json
digest = compatibility.digest
resolve_path = compatibility.resolve_path


def close(a, b):

    return math.isclose(
        a,
        b,
        rel_tol=1e-5,
        abs_tol=1e-5
    )


def relative(path):

    return Path(path).resolve().relative_to(
        ROOT
    ).as_posix()


@contextmanager
def independent_replay_context(participant_dir):

    original_directory = independent.PROFILE_DIR

    try:

        independent.PROFILE_DIR = participant_dir

        yield

    finally:

        independent.PROFILE_DIR = original_directory


def verify_provenance(
    participant_id,
    generation_path,
    original,
    protected
):

    generation = read_json(generation_path)

    participant_dir = (
        ROOT / "baseline" / "profiles"
        / participant_id
    ).resolve()

    experimental_dir = (
        participant_dir / "experimental_baselines"
    )

    require(
        generation_path.parent == experimental_dir,
        "Generation report outside participant directory."
    )

    baseline_path = resolve_path(
        generation["baseline_file"]
    )

    require(
        baseline_path.parent == experimental_dir,
        "Candidate baseline outside participant directory."
    )

    require(
        baseline_path.is_file()
        and digest(baseline_path)
        == generation["baseline_sha256"],
        "Candidate baseline hash mismatch."
    )

    baseline = read_json(baseline_path)

    profile = original["profile"]

    history = baseline["version_history"]

    config = baseline["configuration"]

    require(
        participant_id
        == generation["participant_id"]
        == baseline["participant_id"]
        == profile["participant_id"],
        "Participant identity mismatch."
    )

    require(
        profile["consent_confirmed"] is True,
        "Participant consent missing."
    )

    require(
        baseline["baseline_version"]
        == generation["baseline_version"]
        == "3.0",
        "Unexpected candidate version."
    )

    require(
        baseline["baseline_activated"] is False
        and generation["baseline_activated"] is False
        and baseline["baseline_status"] == "PROVISIONAL",
        "Candidate must remain provisional and inactive."
    )

    require(
        baseline["independent_loading_verified"] is False
        and baseline["live_runtime_verified"] is False
        and generation["independent_verification_pending"]
        is True,
        "Unexpected verification state."
    )

    require(
        generation["protected_files_unchanged"] is True
        and generation["profile_modified"] is False,
        "Generation integrity verification failed."
    )

    require(
        baseline["calibration_session_id"]
        == profile["calibration_session_id"],
        "Calibration identity mismatch."
    )

    require(
        baseline["session_ids"]
        == profile["session_ids"]
        == original["baseline"]["session_ids"],
        "Session inventory mismatch."
    )

    session_count = len(baseline["session_ids"])

    require(
        session_count >= 2
        and len(set(baseline["session_ids"]))
        == session_count
        and baseline["session_count"]
        == generation["session_count"]
        == profile["required_sessions"]
        == session_count,
        "Session count mismatch."
    )

    require(
        baseline["feature_count"]
        == generation["feature_count"]
        == len(FEATURES),
        "Feature count mismatch."
    )

    require(
        set(baseline["baseline_statistics"])
        == set(FEATURES),
        "Feature inventory mismatch."
    )

    require(
        baseline["session_duration_seconds"] == 300
        and baseline["minimum_time_coverage_percent"] == 90,
        "Unsupported observation requirements."
    )

    require(
        original["baseline_version"] == "2.0"
        and original["baseline_activated"] is True,
        "Active original V2 baseline required."
    )

    require(
        original["baseline_sha256"]
        == history["previous_baseline_sha256"]
        == generation["original_baseline_sha256"],
        "Original baseline hash mismatch."
    )

    require(
        resolve_path(history["previous_baseline_file"])
        == Path(original["baseline_path"]).resolve(),
        "Original baseline path mismatch."
    )

    require(
        history["original_configuration"]
        == original["configuration"],
        "Original configuration mismatch."
    )

    require(
        history["generation_method"]
        == "GENERALIZED_OFFLINE_EAR_THRESHOLD_REPLAY"
        and history["original_recordings_reused"] is True
        and history["original_replay_verified"] is True
        and history["original_calibration_modified"] is False
        and history["runtime_closed_threshold_changed"] is False,
        "Unexpected generation method."
    )

    for name, expected in (
        generation["protected_source_files"].items()
    ):

        path = resolve_path(name)

        require(
            path.is_relative_to(ROOT)
            and path.is_file()
            and digest(path) == expected,
            f"Protected source integrity failed: {name}"
        )

        protected[path] = expected

    report_path = resolve_path(
        history["compatibility_report"]
    )

    require(
        report_path
        == resolve_path(
            generation["source_compatibility_report"]
        )
        and digest(report_path)
        == history["compatibility_report_sha256"]
        == generation["source_compatibility_sha256"],
        "Compatibility report integrity failed."
    )

    report = read_json(report_path)

    require(
        report["participant_id"] == participant_id
        and report["status"]
        == "CANDIDATE_COMPATIBILITY_PASSED"
        and report["original_baseline_sha256"]
        == original["baseline_sha256"],
        "Compatibility provenance mismatch."
    )

    require(
        report["accepted_session_ids"]
        == baseline["session_ids"],
        "Compatibility session inventory mismatch."
    )

    optimization_path = resolve_path(
        report["optimization_report"]
    )

    require(
        digest(optimization_path)
        == report["optimization_report_sha256"],
        "Optimization report integrity failed."
    )

    optimization, selected = (
        compatibility.load_optimization_report(
            participant_id,
            optimization_path,
            original
        )
    )

    require(
        selected is not None,
        "No verified optimization candidate."
    )

    candidate = report["selected_candidate"]

    require(
        history["selected_candidate"]
        == generation["selected_candidate"]
        == candidate["name"]
        == selected["name"],
        "Candidate identity mismatch."
    )

    require(
        candidate["configuration"]
        == selected["configuration"],
        "Candidate configuration mismatch."
    )

    expected_config = deepcopy(
        selected["configuration"]
    )

    expected_config["configuration"] = (
        "GENERALIZED_REPLAY_COMPATIBLE"
    )

    expected_config["validation_status"] = (
        "OFFLINE_REPLAY_VERIFIED_PENDING_LIVE_VALIDATION"
    )

    require(
        config
        == generation["configuration"]
        == expected_config,
        "Generated configuration mismatch."
    )

    require(
        config["closed_threshold"]
        == original["configuration"]["closed_threshold"],
        "Original closed threshold changed."
    )

    require(
        any(
            close(
                config["open_threshold"],
                original["configuration"]["open_threshold"]
                + offset
            )
            for offset in [
                -0.01, -0.02, -0.03, -0.04
            ]
        ),
        "Unexpected open threshold adjustment."
    )

    require(
        config["open_threshold"]
        - config["closed_threshold"]
        >= 0.03 - 1e-12,
        "Insufficient threshold separation."
    )

    recordings, acceptance_path = (
        compatibility.load_recordings(original)
    )

    require(
        acceptance_path
        == resolve_path(baseline["quality_report"])
        and digest(acceptance_path)
        == baseline["quality_report_sha256"],
        "Original acceptance report mismatch."
    )

    require(
        set(recordings) == set(baseline["session_ids"]),
        "Recording inventory mismatch."
    )

    protected[baseline_path] = digest(baseline_path)
    protected[generation_path] = digest(generation_path)
    protected[report_path] = digest(report_path)
    protected[optimization_path] = digest(optimization_path)
    protected[acceptance_path] = digest(acceptance_path)

    for path_key in [
        "frame_file",
        "recording_summary"
    ]:

        path = resolve_path(
            optimization[path_key]
        )

        protected[path] = digest(path)

    print("Candidate provenance verification: PASS")
    print("Original active baseline verification: PASS")
    print("Candidate threshold verification: PASS")
    print("Recording source integrity: PASS")

    return baseline, baseline_path, participant_dir


def verify_independent_replay(
    baseline,
    participant_dir
):

    stored_sessions = {
        item["session_id"]: item
        for item in baseline["session_features"]
    }

    require(
        len(stored_sessions)
        == len(baseline["session_features"])
        and set(stored_sessions)
        == set(baseline["session_ids"]),
        "Stored session inventory mismatch."
    )

    replayed_sessions = []

    feature_checks = 0
    observation_checks = 0
    event_checks = 0

    config = baseline["configuration"]

    original_directory = independent.PROFILE_DIR

    with independent_replay_context(
        participant_dir
    ):

        for number, session_id in enumerate(
            baseline["session_ids"],
            start=1
        ):

            replayed = independent.replay_session(
                session_id,
                config
            )

            stored = stored_sessions[session_id]

            require(
                set(replayed["features"])
                == set(stored["features"])
                == set(FEATURES),
                "Session feature inventory mismatch."
            )

            for name in FEATURES:

                require(
                    close(
                        replayed["features"][name],
                        stored["features"][name]
                    ),
                    f"Feature mismatch: {session_id}/{name}"
                )

                feature_checks += 1

            for name in [
                "blink_candidates",
                "extended_closures",
                "prolonged_closures",
                "complete_events",
                "rejected_events",
                "recovered_reopenings",
                "rejection_reasons"
            ]:

                require(
                    replayed[name] == stored[name],
                    f"Event mismatch: {session_id}/{name}"
                )

                event_checks += 1

            for name in [
                "valid_observation_seconds",
                "known_state_seconds",
                "unknown_state_seconds",
                "closed_state_seconds",
                "time_coverage_percent",
                "known_state_coverage_percent",
                "perclos"
            ]:

                require(
                    close(
                        replayed["observation"][name],
                        stored["observation"][name]
                    ),
                    f"Observation mismatch: {session_id}/{name}"
                )

                observation_checks += 1

            require(
                replayed["valid_frames"]
                == stored["valid_frames"],
                "Valid frame count mismatch."
            )

            observation = replayed["observation"]

            require(
                observation["time_coverage_percent"] >= 90
                and observation[
                    "known_state_coverage_percent"
                ] >= 90,
                "Observation coverage failed."
            )

            require(
                replayed["prolonged_closures"] == 0
                and replayed["blink_candidates"] >= 2,
                "Baseline event quality failed."
            )

            replayed_sessions.append(replayed)

            print(
                f"\nSession {number}: PASS"
            )

            print(
                "  Blink candidates:",
                replayed["blink_candidates"]
            )

            print(
                "  Rejected events:",
                replayed["rejected_events"]
            )

            print(
                "  Known-state coverage:",
                round(
                    observation[
                        "known_state_coverage_percent"
                    ],
                    4
                )
            )

    require(
        independent.PROFILE_DIR == original_directory,
        "Independent replay context not restored."
    )

    return replayed_sessions, {
        "feature_checks_passed": feature_checks,
        "observation_checks_passed": observation_checks,
        "event_checks_passed": event_checks
    }


def verify_statistics(
    baseline,
    original,
    replayed_sessions
):

    checks = 0
    zero_variance = []

    session_count = len(replayed_sessions)

    for name in FEATURES:

        values = [
            session["features"][name]
            for session in replayed_sessions
        ]

        calculated = {
            "mean": statistics.mean(values),
            "standard_deviation":
                statistics.stdev(values),
            "median": statistics.median(values),
            "minimum": min(values),
            "maximum": max(values)
        }

        stored = baseline["baseline_statistics"][name]

        require(
            stored["sample_count"] == session_count,
            f"Sample count mismatch: {name}"
        )

        require(
            stored["unit"]
            == original["statistics"][name]["unit"],
            f"Feature unit mismatch: {name}"
        )

        is_zero = (
            calculated["standard_deviation"] == 0
        )

        require(
            stored["zero_variance"] == is_zero,
            f"Zero variance mismatch: {name}"
        )

        if is_zero:
            zero_variance.append(name)

        require(
            len(stored["session_values"])
            == session_count
            and all(
                close(a, b)
                for a, b in zip(
                    values,
                    stored["session_values"]
                )
            ),
            f"Session value mismatch: {name}"
        )

        for key, value in calculated.items():

            require(
                close(value, stored[key]),
                f"Statistic mismatch: {name}/{key}"
            )

            checks += 1

    require(
        sorted(zero_variance)
        == sorted(baseline["zero_variance_features"]),
        "Zero variance feature inventory mismatch."
    )

    return checks


def verify_aggregates(
    baseline,
    sessions
):

    aggregates = {
        "total_valid_frames":
            sum(s["valid_frames"] for s in sessions),

        "total_blink_candidates":
            sum(s["blink_candidates"] for s in sessions),

        "total_complete_events":
            sum(s["complete_events"] for s in sessions),

        "total_rejected_events":
            sum(s["rejected_events"] for s in sessions),

        "total_valid_observation_seconds":
            sum(
                s["observation"][
                    "valid_observation_seconds"
                ]
                for s in sessions
            ),

        "minimum_known_state_coverage":
            min(
                s["observation"][
                    "known_state_coverage_percent"
                ]
                for s in sessions
            )
    }

    total_time = aggregates[
        "total_valid_observation_seconds"
    ]

    attempts = (
        aggregates["total_complete_events"]
        + aggregates["total_rejected_events"]
    )

    require(
        total_time > 0 and attempts > 0,
        "Invalid aggregate measurements."
    )

    aggregates["pooled_blink_rate"] = (
        aggregates["total_blink_candidates"]
        / (total_time / 60)
    )

    aggregates["pooled_rejection_percent"] = (
        100 * aggregates["total_rejected_events"]
        / attempts
    )

    integer_keys = {
        "total_valid_frames",
        "total_blink_candidates",
        "total_complete_events",
        "total_rejected_events"
    }

    for name, value in aggregates.items():

        if name in integer_keys:

            require(
                value == baseline[name],
                f"Aggregate count mismatch: {name}"
            )

        else:

            require(
                close(value, baseline[name]),
                f"Aggregate mismatch: {name}"
            )

    return aggregates


def verify_deviation_engine(
    baseline,
    baseline_path,
    original
):

    runtime_data = dict(original)

    runtime_data.update({
        "baseline": baseline,

        "statistics":
            baseline["baseline_statistics"],

        "configuration":
            baseline["configuration"],

        "baseline_path": str(baseline_path),

        "baseline_sha256":
            digest(baseline_path),

        "baseline_version": "3.0",

        "baseline_activated": False,

        "zero_variance_features":
            baseline["zero_variance_features"],

        "reference_duration_seconds": 300
    })

    reference_features = {
        name:
            baseline["baseline_statistics"][name]["mean"]
        for name in FEATURES
    }

    comparison = deviation.compare_parameters(
        reference_features,
        runtime_data,
        observation_duration_seconds=300,
        valid_observation_seconds=300,
        known_state_seconds=300
    )

    require(
        comparison["comparison_status"]
        == "COMPARISON_COMPLETED",
        "Deviation engine rejected candidate baseline."
    )

    require(
        set(comparison["feature_results"])
        == set(FEATURES),
        "Deviation feature inventory mismatch."
    )

    for name, result in (
        comparison["feature_results"].items()
    ):

        require(
            close(result["difference"], 0),
            f"Reference deviation mismatch: {name}"
        )

    print("Deviation engine compatibility: PASS")


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--participant",
        required=True
    )

    parser.add_argument(
        "--generation-report",
        required=True
    )

    args = parser.parse_args()

    participant_id = (
        participant_manager.validate_participant_id(
            args.participant
        )
    )

    generation_path = resolve_path(
        args.generation_report
    )

    print("=" * 70)
    print("GENERALIZED INDEPENDENT BASELINE VERIFICATION")
    print("=" * 70)

    protected = manager.protected_snapshot()

    protected[generation_path] = digest(
        generation_path
    )

    try:

        original = manager.load_baseline(
            participant_id,
            selection="active"
        )

        baseline, baseline_path, participant_dir = (
            verify_provenance(
                participant_id,
                generation_path,
                original,
                protected
            )
        )

        print("\n--- INDEPENDENT RAW-DATA REPLAY ---")

        sessions, checks = (
            verify_independent_replay(
                baseline,
                participant_dir
            )
        )

        stats_checks = verify_statistics(
            baseline,
            original,
            sessions
        )

        aggregates = verify_aggregates(
            baseline,
            sessions
        )

        verify_deviation_engine(
            baseline,
            baseline_path,
            original
        )

        require(
            read_json(
                participant_dir / "profile.json"
            ) == original["profile"],
            "Participant profile changed."
        )

    finally:

        manager.verify_protected(protected)

    session_count = len(sessions)

    require(
        checks["feature_checks_passed"]
        == session_count * len(FEATURES)
        and checks["observation_checks_passed"]
        == session_count * 7
        and checks["event_checks_passed"]
        == session_count * 7
        and stats_checks == len(FEATURES) * 5
        and len(aggregates) == 8,
        "Incomplete independent verification."
    )

    report = {
        "participant_id": participant_id,

        "status":
            "INDEPENDENT_VERIFICATION_PASSED",

        "verified_at":
            datetime.now().isoformat(),

        "baseline_version": "3.0",

        "baseline_file":
            relative(baseline_path),

        "baseline_sha256":
            digest(baseline_path),

        "generation_report":
            relative(generation_path),

        "generation_report_sha256":
            digest(generation_path),

        "original_baseline_sha256":
            original["baseline_sha256"],

        "configuration":
            baseline["configuration"],

        "session_ids":
            baseline["session_ids"],

        "replayed_sessions": sessions,

        "aggregates": aggregates,

        **checks,

        "statistical_checks_passed":
            stats_checks,

        "aggregate_checks_passed":
            len(aggregates),

        "deviation_engine_compatible": True,

        "protected_files_verified":
            len(protected),

        "protected_files_unchanged": True,

        "original_baseline_preserved": True,

        "profile_modified": False,

        "independent_loading_verified": True,

        "baseline_activated": False,

        "live_runtime_verified": False,

        "clinical_validation": False,

        "driving_validation": False,

        "detection_accuracy_established": False
    }

    output_dir = RESULTS / participant_id

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    stamp = datetime.now().strftime(
        "%Y%m%d_%H%M%S_%f"
    )

    output_path = (
        output_dir
        / f"independent_verification_{stamp}.json"
    )

    with output_path.open(
        "x",
        encoding="utf-8"
    ) as file:

        json.dump(
            report,
            file,
            indent=2,
            allow_nan=False
        )

    manager.verify_protected(protected)

    print("\n" + "=" * 70)
    print("FINAL INDEPENDENT VERIFICATION SUMMARY")
    print("=" * 70)

    print("Participant:", participant_id)
    print("Candidate baseline version: 3.0")

    print(
        "Independent raw-data sessions:",
        f"{session_count}/{session_count}"
    )

    print(
        "Feature checks:",
        f"{checks['feature_checks_passed']}/"
        f"{session_count * len(FEATURES)}"
    )

    print(
        "Observation checks:",
        f"{checks['observation_checks_passed']}/"
        f"{session_count * 7}"
    )

    print(
        "Event checks:",
        f"{checks['event_checks_passed']}/"
        f"{session_count * 7}"
    )

    print(
        "Statistical checks:",
        f"{stats_checks}/{len(FEATURES) * 5}"
    )

    print(
        "Aggregate checks:",
        f"{len(aggregates)}/8"
    )

    print("Deviation engine compatibility: PASS")
    print("Protected files verified:", len(protected))
    print("Protected files unchanged: YES")
    print("Original baseline preserved: YES")
    print("Participant profile modified: NO")
    print("New baseline activated: NO")
    print("Webcam opened: NO")

    print("\nVerification report:", output_path)

    print("\nGENERALIZED INDEPENDENT VERIFICATION PASSED")
    print("RUNTIME INTEGRATION PENDING")


if __name__ == "__main__":
    main()
