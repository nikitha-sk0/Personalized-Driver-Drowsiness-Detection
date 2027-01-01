
import argparse
import csv
import json
import math
import hashlib
import importlib

from pathlib import Path
from datetime import datetime
from collections import Counter


ROOT = Path(__file__).resolve().parent.parent

RESULTS = (
    ROOT / "results" / "Generalized_Compatibility"
)

manager = importlib.import_module(
    "89_generalized_baseline_manager"
)

generator = importlib.import_module(
    "72_participant_baseline_generation"
)

detector_module = importlib.import_module(
    "50_refined_blink_detector"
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

EVENT_KEYS = [
    "complete_events",
    "rejected_events",
    "blink_candidates",
    "extended_closures",
    "prolonged_closures"
]


def require(condition, message):

    if not condition:
        raise RuntimeError(message)


def read_json(path):

    return json.loads(
        Path(path).read_text(
            encoding="utf-8-sig"
        )
    )


def read_csv(path):

    with Path(path).open(
        newline="", encoding="utf-8-sig"
    ) as file:

        return list(csv.DictReader(file))


def digest(path):

    return hashlib.sha256(
        Path(path).read_bytes()
    ).hexdigest()


def close(a, b, tolerance=1e-8):

    return math.isclose(
        a, b,
        rel_tol=tolerance,
        abs_tol=tolerance
    )


def resolve_path(value):

    path = Path(value)

    if not path.is_absolute():
        path = ROOT / path

    return path.resolve()


def load_optimization_report(
    participant_id,
    report_path,
    data
):

    report = read_json(report_path)

    require(
        report["participant_id"] == participant_id,
        "Optimization participant mismatch."
    )

    require(
        report["baseline_sha256"]
        == data["baseline_sha256"],
        "Optimization baseline hash mismatch."
    )

    require(
        report["original_configuration"]
        == data["configuration"],
        "Original configuration mismatch."
    )

    require(
        report["protected_files_unchanged"] is True
        and report["thresholds_activated"] is False,
        "Optimization integrity verification failed."
    )

    for path_key, hash_key in [
        ("frame_file", "frame_sha256"),
        ("recording_summary", "recording_summary_sha256")
    ]:

        path = resolve_path(report[path_key])

        require(
            path.is_file()
            and digest(path) == report[hash_key],
            f"Optimization source mismatch: {path}"
        )

    if report["status"] == "ORIGINAL_CONFIGURATION_PASSES":

        return report, None

    require(
        report["status"]
        == "CANDIDATE_REQUIRES_VERIFICATION",
        "No eligible optimization candidate."
    )

    selected = report["selected_candidate"]

    require(
        selected is not None
        and selected["all_windows_passed"] is True,
        "Candidate coverage verification failed."
    )

    require(
        selected in report["results"],
        "Selected candidate missing from results."
    )

    require(
        selected["total_windows"] > 0
        and selected["windows_passed"]
        == selected["total_windows"],
        "Incomplete observation window verification."
    )

    require(
        selected["minimum_window_valid_coverage"] >= 90
        and selected["minimum_window_known_coverage"] >= 90,
        "Candidate coverage below requirement."
    )

    config = selected["configuration"]

    original = data["configuration"]

    require(
        set(config) == set(original),
        "Configuration inventory mismatch."
    )

    for key in original:

        if key not in {
            "open_threshold",
            "closed_threshold"
        }:

            require(
                config[key] == original[key],
                f"Unexpected configuration change: {key}"
            )

    require(
        math.isfinite(config["open_threshold"])
        and math.isfinite(config["closed_threshold"])
        and 0 <= config["closed_threshold"]
        < config["open_threshold"],
        "Invalid candidate thresholds."
    )

    require(
        close(
            config["closed_threshold"],
            original["closed_threshold"]
        ),
        "Closed threshold changed. "
        "Separate safety review required."
    )

    require(
        any(
            close(
                config["open_threshold"],
                original["open_threshold"] + offset
            )
            for offset in [
                -0.01, -0.02, -0.03, -0.04
            ]
        ),
        "Unsupported open threshold adjustment."
    )

    require(
        config["open_threshold"]
        - config["closed_threshold"]
        >= 0.03 - 1e-12,
        "Insufficient threshold separation."
    )

    print("Optimization report verification: PASS")

    return report, selected


def load_recordings(data):

    participant_id = data["participant_id"]

    baseline = data["baseline"]
    profile = data["profile"]

    participant_dir = (
        ROOT / "baseline" / "profiles"
        / participant_id
    ).resolve()

    acceptance_path = resolve_path(
        baseline["quality_report"]
    )

    require(
        acceptance_path.is_relative_to(
            participant_dir
        ),
        "Acceptance report outside participant directory."
    )

    require(
        digest(acceptance_path)
        == baseline["quality_report_sha256"],
        "Acceptance report hash mismatch."
    )

    acceptance = read_json(acceptance_path)

    require(
        acceptance["participant_id"] == participant_id
        and acceptance["baseline_sessions_accepted"] is True
        and acceptance["all_technical_checks_passed"] is True,
        "Baseline acceptance verification failed."
    )

    session_ids = baseline["session_ids"]

    require(
        session_ids == acceptance["session_ids"]
        == profile["session_ids"],
        "Accepted session inventory mismatch."
    )

    require(
        len(session_ids) == profile["required_sessions"]
        and len(session_ids) >= 2
        and len(set(session_ids)) == len(session_ids),
        "Invalid accepted session count."
    )

    reports = {
        item["session_id"]: item
        for item in acceptance["session_reports"]
    }

    require(
        len(reports) == len(acceptance["session_reports"])
        and set(reports) == set(session_ids),
        "Acceptance report inventory mismatch."
    )

    recordings = {}

    for session_id in session_ids:

        report = reports[session_id]

        require(
            report["passed"] is True,
            "Unaccepted recording encountered."
        )

        folder = (
            participant_dir / "sessions" / session_id
        ).resolve()

        require(
            folder.parent
            == participant_dir / "sessions",
            "Invalid session directory."
        )

        source_hashes = report["source_file_hashes"]

        require(
            {
                "session_metadata.json",
                "synchronized_frames.csv",
                "blink_events.csv"
            }.issubset(source_hashes),
            "Required source hashes missing."
        )

        for filename, expected in source_hashes.items():

            path = (folder / filename).resolve()

            require(
                path.parent == folder
                and path.is_file()
                and digest(path) == expected,
                f"Source integrity failure: {path}"
            )

        metadata = read_json(
            folder / "session_metadata.json"
        )

        frames = read_csv(
            folder / "synchronized_frames.csv"
        )

        events = read_csv(
            folder / "blink_events.csv"
        )

        require(
            metadata["participant_id"] == participant_id
            and metadata["session_id"] == session_id,
            "Recording identity mismatch."
        )

        require(
            len(frames) == report["total_frames"]
            and len(events) == report["complete_events"],
            "Recording count mismatch."
        )

        recordings[session_id] = {
            "frames": frames,
            "events": events,
            "report": report
        }

    print("Accepted recordings:", len(recordings))
    print("Recording source integrity: PASS")

    return recordings, acceptance_path


def replay_session(
    session_id,
    recording,
    config,
    duration,
    minimum_coverage
):

    detector = detector_module.BlinkDetector(
        open_threshold=config["open_threshold"],
        closed_threshold=config["closed_threshold"],
        max_frame_gap=config["max_frame_gap_seconds"],
        max_transition_time=config["max_transition_seconds"]
    )

    replay_frames = []
    replay_events = []

    state_counts = Counter()

    mismatches = 0
    previous_timestamp = None

    for row in recording["frames"]:

        timestamp = float(
            row["timestamp_seconds"]
        )

        require(
            math.isfinite(timestamp)
            and timestamp >= 0
            and (
                previous_timestamp is None
                or timestamp > previous_timestamp
            ),
            "Invalid recording timestamps."
        )

        previous_timestamp = timestamp

        valid = (
            row["valid_measurement"] == "1"
            and row["face_count"] == "1"
            and bool(row["average_ear"])
        )

        ear = (
            float(row["average_ear"])
            if valid else None
        )

        valid = (
            valid
            and math.isfinite(ear)
            and ear >= 0
        )

        if not valid:
            ear = None

        previous_state = detector.state

        event = detector.update(
            ear, timestamp
        )

        state = detector.state

        state_counts[state] += 1

        if state != row["current_state"]:
            mismatches += 1

        new_row = dict(row)

        new_row["previous_state"] = previous_state
        new_row["current_state"] = state

        new_row["state_changed"] = str(
            int(previous_state != state)
        )

        new_row["event_id"] = ""
        new_row["rejection_reason"] = ""

        if event is not None:

            event_id = len(replay_events) + 1

            event_row = {
                key: str(value)
                for key, value in event.items()
            }

            event_row["event_id"] = str(event_id)

            replay_events.append(event_row)

            new_row["event_id"] = str(event_id)

        replay_frames.append(new_row)

    detector.reset()

    result = generator.refined.extract_features(
        replay_events,
        replay_frames,
        config,
        duration
    )

    observation = result["observation"]

    complete = len(replay_events)
    rejected = detector.rejected_count

    attempts = complete + rejected

    result.update({
        "session_id": session_id,
        "complete_events": complete,
        "rejected_events": rejected,
        "rejection_percent": (
            100 * rejected / attempts
            if attempts else 0.0
        ),
        "unknown_frames": state_counts["UNKNOWN"],
        "state_mismatches": mismatches,
        "recovered_reopenings":
            detector.recovered_reopenings,
        "rejection_reasons":
            dict(detector.rejection_reasons),
        "coverage_passed": (
            observation["time_coverage_percent"]
            >= minimum_coverage
            and observation["known_state_coverage_percent"]
            >= minimum_coverage
        ),
        "valid_frames": sum(
            row["valid_measurement"] == "1"
            and row["face_count"] == "1"
            for row in recording["frames"]
        )
    })

    return result


def verify_original(data, recordings):

    baseline = data["baseline"]
    config = data["configuration"]

    duration = float(
        baseline["session_duration_seconds"]
    )

    minimum_coverage = float(
        data["profile"]["minimum_time_coverage_percent"]
    )

    stored_features = {
        item["session_id"]: item["features"]
        for item in baseline["session_features"]
    }

    require(
        set(stored_features) == set(recordings),
        "Stored feature inventory mismatch."
    )

    stored_checks = 0
    replay_checks = 0
    event_checks = 0

    original_sessions = []

    for session_id, recording in recordings.items():

        reference = generator.refined.extract_features(
            recording["events"],
            recording["frames"],
            config,
            duration
        )

        for name in FEATURES:

            require(
                close(
                    reference["features"][name],
                    stored_features[session_id][name]
                ),
                f"Stored feature mismatch: {name}"
            )

            stored_checks += 1

        replayed = replay_session(
            session_id,
            recording,
            config,
            duration,
            minimum_coverage
        )

        require(
            replayed["state_mismatches"] == 0,
            f"Original state replay mismatch: {session_id}"
        )

        for key in EVENT_KEYS:

            require(
                replayed[key] == recording["report"][key],
                f"Original event mismatch: {key}"
            )

            event_checks += 1

        for name in FEATURES:

            require(
                close(
                    replayed["features"][name],
                    stored_features[session_id][name],
                    tolerance=1e-5
                ),
                f"Original replay feature mismatch: {name}"
            )

            replay_checks += 1

        original_sessions.append(replayed)

    original_statistics = (
        generator.original.calculate_baseline(
            original_sessions
        )
    )

    statistical_checks = 0

    for name in FEATURES:

        for key in [
            "mean",
            "standard_deviation",
            "median",
            "minimum",
            "maximum"
        ]:

            require(
                close(
                    original_statistics[name][key],
                    data["statistics"][name][key],
                    tolerance=1e-5
                ),
                f"Original statistic mismatch: {name}/{key}"
            )

            statistical_checks += 1

    print("\n--- ORIGINAL REPLAY VERIFICATION ---")
    print("Stored feature checks:", stored_checks)
    print("Replay feature checks:", replay_checks)
    print("Event count checks:", event_checks)
    print("Statistical checks:", statistical_checks)
    print("State mismatches: 0")
    print("Original replay verification: PASS")

    return {
        "stored_feature_checks": stored_checks,
        "replay_feature_checks": replay_checks,
        "event_count_checks": event_checks,
        "statistical_checks": statistical_checks,
        "state_mismatches": 0,
        "original_replay_verified": True
    }


def evaluate_candidate(
    data,
    recordings,
    selected
):

    config = selected["configuration"]

    duration = float(
        data["baseline"]["session_duration_seconds"]
    )

    minimum_coverage = float(
        data["profile"]["minimum_time_coverage_percent"]
    )

    sessions = []

    for number, (session_id, recording) in enumerate(
        recordings.items(), start=1
    ):

        result = replay_session(
            session_id,
            recording,
            config,
            duration,
            minimum_coverage
        )

        result["session_number"] = number

        features = result["features"]
        observation = result["observation"]

        require(
            result["coverage_passed"],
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
            result["prolonged_closures"] == 0
            and features["long_closure_count"] == 0,
            f"Session {number}: prolonged closure detected."
        )

        require(
            result["blink_candidates"] >= 2,
            f"Session {number}: insufficient blink events."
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
                result["blink_candidates"]
                / (valid_time / 60)
            ),
            "Blink rate verification failed."
        )

        sessions.append(result)

        print(
            f"Session {number}: PASS | "
            f"Known coverage: "
            f"{observation['known_state_coverage_percent']:.4f}%"
        )

    statistics = (
        generator.original.calculate_baseline(
            sessions
        )
    )

    total_complete = sum(
        item["complete_events"]
        for item in sessions
    )

    total_rejected = sum(
        item["rejected_events"]
        for item in sessions
    )

    attempts = total_complete + total_rejected

    total_valid_frames = sum(
        item["valid_frames"]
        for item in sessions
    )

    require(
        total_valid_frames
        == data["baseline"]["total_valid_frames"],
        "Original valid frame count mismatch."
    )

    return {
        "name": selected["name"],
        "configuration": config,
        "sessions": sessions,
        "statistics": statistics,
        "coverage_passes": len(sessions),
        "minimum_known_coverage": min(
            item["observation"][
                "known_state_coverage_percent"
            ]
            for item in sessions
        ),
        "total_valid_frames": total_valid_frames,
        "total_complete_events": total_complete,
        "total_rejected_events": total_rejected,
        "total_blink_candidates": sum(
            item["blink_candidates"]
            for item in sessions
        ),
        "total_prolonged_closures": sum(
            item["prolonged_closures"]
            for item in sessions
        ),
        "pooled_rejection_percent": (
            100 * total_rejected / attempts
            if attempts else 0.0
        )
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
    print("GENERALIZED BASELINE COMPATIBILITY")
    print("=" * 70)

    protected = manager.protected_snapshot()

    protected[report_path] = digest(report_path)

    try:

        data = manager.load_baseline(
            participant_id,
            selection="active"
        )

        optimization, selected = (
            load_optimization_report(
                participant_id,
                report_path,
                data
            )
        )

        for path_key in [
            "frame_file",
            "recording_summary"
        ]:

            path = resolve_path(
                optimization[path_key]
            )

            protected[path] = digest(path)

        if selected is None:

            print("\nORIGINAL CONFIGURATION PASSES")
            print("Baseline regeneration required: NO")
            print("Existing baseline retained.")

            return

        require(
            data["baseline_version"] == "2.0"
            and data["baseline_activated"] is True,
            "An active standard V2 baseline is required."
        )

        require(
            float(
                data["reference_duration_seconds"]
            ) == 300
            and float(
                data["profile"][
                    "minimum_time_coverage_percent"
                ]
            ) == 90,
            "Unsupported observation requirements."
        )

        recordings, acceptance_path = (
            load_recordings(data)
        )

        protected[acceptance_path] = digest(
            acceptance_path
        )

        original_verification = verify_original(
            data, recordings
        )

        print("\n--- CANDIDATE BASELINE REPLAY ---")

        candidate = evaluate_candidate(
            data,
            recordings,
            selected
        )

        print("\n--- CANDIDATE STATISTICS ---")

        print(
            f"{'PARAMETER':25s}"
            f"{'MEAN':>14s}"
            f"{'STD DEV':>14s}"
        )

        for name in FEATURES:

            item = candidate["statistics"][name]

            print(
                f"{name:25s}"
                f"{item['mean']:14.6f}"
                f"{item['standard_deviation']:14.6f}"
            )

    finally:

        manager.verify_protected(protected)

    report = {
        "participant_id": participant_id,
        "created_at": datetime.now().isoformat(),
        "status": "CANDIDATE_COMPATIBILITY_PASSED",
        "optimization_report": str(report_path),
        "optimization_report_sha256": digest(report_path),
        "original_baseline_file": str(data["baseline_path"]),
        "original_baseline_sha256": data["baseline_sha256"],
        "original_configuration": data["configuration"],
        "acceptance_report": str(acceptance_path),
        "acceptance_report_sha256": digest(acceptance_path),
        "accepted_session_ids": list(recordings),
        "original_verification": original_verification,
        "selected_candidate": candidate,
        "protected_files_unchanged": True,
        "new_baseline_generated": False,
        "thresholds_activated": False,
        "profile_modified": False,
        "ground_truth_available": False,
        "clinical_validation": False,
        "driving_validation": False
    }

    output_dir = RESULTS / participant_id

    output_dir.mkdir(
        parents=True, exist_ok=True
    )

    stamp = datetime.now().strftime(
        "%Y%m%d_%H%M%S_%f"
    )

    output_path = (
        output_dir
        / f"baseline_compatibility_{stamp}.json"
    )

    with output_path.open(
        "x", encoding="utf-8"
    ) as file:

        json.dump(
            report,
            file,
            indent=2,
            allow_nan=False
        )

    manager.verify_protected(protected)

    print("\n--- FINAL VERIFICATION SUMMARY ---")
    print("Participant:", participant_id)
    print("Accepted sessions:", len(recordings))
    print("Features:", len(FEATURES))

    print(
        "Candidate sessions passed:",
        candidate["coverage_passes"]
    )

    print(
        "Minimum known coverage:",
        candidate["minimum_known_coverage"]
    )

    print(
        "Valid frames:",
        candidate["total_valid_frames"]
    )

    print(
        "Blink candidates:",
        candidate["total_blink_candidates"]
    )

    print(
        "Prolonged closures:",
        candidate["total_prolonged_closures"]
    )

    print("Protected files verified:", len(protected))
    print("Protected files unchanged: YES")
    print("New baseline generated: NO")
    print("Existing baseline modified: NO")
    print("Profile modified: NO")
    print("Thresholds activated: NO")
    print("Webcam opened: NO")
    print("Report:", output_path)

    print("\nGENERALIZED COMPATIBILITY PASSED")


if __name__ == "__main__":
    main()
