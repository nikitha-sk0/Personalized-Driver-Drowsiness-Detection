
import csv
import json
import math
import hashlib
import statistics
import importlib

from pathlib import Path
from datetime import datetime


ROOT = Path(__file__).resolve().parents[1]

PID = "P002"

PROFILE_DIR = ROOT / "baseline" / "profiles" / PID

BASELINE_DIR = PROFILE_DIR / "generated_baselines"

PROFILE_FILE = PROFILE_DIR / "profile.json"

V3_FILE = BASELINE_DIR / "personalized_baseline_v3.json"

GENERATION_REPORT = (
    BASELINE_DIR
    / "compatible_baseline_generation_20261216_001803_034398.json"
)

RESULTS = ROOT / "results" / "Threshold_Compatibility" / PID

detector_module = importlib.import_module(
    "50_refined_blink_detector"
)

original_loader = importlib.import_module(
    "73_participant_baseline_loading"
)

deviation = importlib.import_module(
    "39_deviation_engine"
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

KNOWN_STATES = {
    "OPEN",
    "CLOSING",
    "CLOSED",
    "REOPENING"
}


def require(condition, message):

    if not condition:
        raise RuntimeError(message)


def read_json(path):

    return json.loads(
        Path(path).read_text(encoding="utf-8-sig")
    )


def digest(path):

    return hashlib.sha256(
        Path(path).read_bytes()
    ).hexdigest()


def close(a, b):

    return math.isclose(
        a,
        b,
        rel_tol=1e-5,
        abs_tol=1e-5
    )


def verify_hashes(protected):

    for name, expected in protected.items():

        path = ROOT / name

        require(
            path.is_file(),
            f"Protected file missing: {name}"
        )

        require(
            digest(path) == expected,
            f"Protected file changed: {name}"
        )


def read_frames(session_id):

    path = (
        PROFILE_DIR
        / "sessions"
        / session_id
        / "synchronized_frames.csv"
    )

    require(
        path.is_file(),
        f"Recording missing: {session_id}"
    )

    with path.open(
        newline="",
        encoding="utf-8-sig"
    ) as file:

        return list(csv.DictReader(file))


def replay_session(session_id, config):

    rows = read_frames(session_id)

    detector = detector_module.BlinkDetector(
        open_threshold=config["open_threshold"],
        closed_threshold=config["closed_threshold"],
        max_frame_gap=config["max_frame_gap_seconds"],
        max_transition_time=config["max_transition_seconds"]
    )

    frames = []
    events = []

    valid_frames = 0
    previous_timestamp = None

    for row in rows:

        timestamp = float(
            row["timestamp_seconds"]
        )

        require(
            math.isfinite(timestamp)
            and timestamp >= 0,
            "Invalid frame timestamp."
        )

        if previous_timestamp is not None:

            require(
                timestamp > previous_timestamp,
                "Non-increasing timestamps."
            )

        previous_timestamp = timestamp

        valid = (
            row["valid_measurement"] == "1"
            and row["face_count"] == "1"
        )

        ear = None

        if valid:

            ear = float(row["average_ear"])

            require(
                math.isfinite(ear) and ear >= 0,
                "Invalid EAR measurement."
            )

            valid_frames += 1

        event = detector.update(
            ear,
            timestamp
        )

        frames.append({
            "timestamp": timestamp,
            "valid": valid,
            "state": detector.state
        })

        if event is not None:

            events.append(event)

    detector.reset("SESSION_ENDED")

    # Independently calculate observation coverage.

    valid_time = 0.0
    known_time = 0.0
    closed_time = 0.0

    for previous, current in zip(
        frames, frames[1:]
    ):

        gap = (
            current["timestamp"]
            - previous["timestamp"]
        )

        if not (
            previous["valid"]
            and current["valid"]
            and 0 < gap <= config["max_frame_gap_seconds"]
        ):

            continue

        valid_time += gap

        if previous["state"] in KNOWN_STATES:

            known_time += gap

            if previous["state"] == "CLOSED":

                closed_time += gap

    require(
        valid_time > 0 and known_time > 0,
        "Insufficient observation time."
    )

    # Separate short, extended and prolonged closures.

    short_events = [
        event for event in events
        if event["closed_eye_time"] < 0.5
    ]

    extended_events = [
        event for event in events
        if 0.5 <= event["closed_eye_time"] < 1.0
    ]

    prolonged_events = [
        event for event in events
        if event["closed_eye_time"] >= 1.0
    ]

    require(
        len(short_events) >= 2,
        "Insufficient short closure candidates."
    )

    require(
        len(events) == (
            len(short_events)
            + len(extended_events)
            + len(prolonged_events)
        ),
        "Event classification mismatch."
    )

    durations = [
        event["blink_duration"]
        for event in short_events
    ]

    features = {

        "blink_duration":
            statistics.mean(durations),

        "eye_closing_time":
            statistics.mean(
                event["closing_time"]
                for event in short_events
            ),

        "eye_reopening_time":
            statistics.mean(
                event["reopening_time"]
                for event in short_events
            ),

        "closed_eye_time":
            statistics.mean(
                event["closed_eye_time"]
                for event in short_events
            ),

        "long_closure_count":
            len(prolonged_events),

        "blink_rate":
            len(short_events) / (valid_time / 60),

        "blink_variability":
            statistics.pstdev(durations),

        "perclos":
            100 * closed_time / known_time
    }

    return {

        "session_id": session_id,

        "valid_frames": valid_frames,

        "features": features,

        "blink_candidates": len(short_events),

        "extended_closures": len(extended_events),

        "prolonged_closures": len(prolonged_events),

        "complete_events": len(events),

        "rejected_events": detector.rejected_count,

        "rejection_reasons":
            dict(detector.rejection_reasons),

        "recovered_reopenings":
            detector.recovered_reopenings,

        "observation": {

            "valid_observation_seconds": valid_time,

            "known_state_seconds": known_time,

            "unknown_state_seconds":
                valid_time - known_time,

            "closed_state_seconds": closed_time,

            "time_coverage_percent":
                100 * valid_time / 300,

            "known_state_coverage_percent":
                100 * known_time / 300,

            "perclos":
                features["perclos"]
        }
    }


def main():

    print("=" * 70)
    print("P002 - INDEPENDENT BASELINE V3 VERIFICATION")
    print("=" * 70)

    baseline = read_json(V3_FILE)

    generation = read_json(GENERATION_REPORT)

    profile = read_json(PROFILE_FILE)

    history = baseline["version_history"]

    config = baseline["configuration"]

    protected = dict(
        generation["protected_source_files"]
    )

    protected[V3_FILE.relative_to(ROOT).as_posix()] = (
        generation["baseline_sha256"]
    )

    protected[
        GENERATION_REPORT.relative_to(ROOT).as_posix()
    ] = digest(GENERATION_REPORT)

    # ==========================================
    # 1. VERIFY SOURCE INTEGRITY
    # ==========================================

    verify_hashes(protected)

    print(
        "Protected source integrity:",
        f"{len(protected)}/{len(protected)} PASS"
    )

    require(
        digest(V3_FILE)
        == generation["baseline_sha256"],
        "V3 baseline hash mismatch."
    )

    require(
        baseline["participant_id"]
        == generation["participant_id"]
        == profile["participant_id"]
        == PID,
        "Participant identity mismatch."
    )

    require(
        baseline["baseline_version"]
        == generation["baseline_version"]
        == "3.0",
        "Incorrect candidate baseline version."
    )

    require(
        baseline["baseline_activated"] is False
        and generation["baseline_activated"] is False,
        "Candidate baseline must remain inactive."
    )

    require(
        baseline["baseline_status"] == "PROVISIONAL",
        "Unexpected baseline status."
    )

    require(
        baseline["calibration_session_id"]
        == profile["calibration_session_id"],
        "Calibration identity mismatch."
    )

    require(
        baseline["session_ids"]
        == profile["session_ids"],
        "Session inventory mismatch."
    )

    require(
        baseline["session_count"] == 3
        and baseline["feature_count"] == 8
        and baseline["session_duration_seconds"] == 300
        and baseline["minimum_time_coverage_percent"] == 90.0,
        "Unexpected baseline requirements."
    )

    require(
        config == generation["configuration"],
        "Generation configuration mismatch."
    )

    require(
        history["selected_candidate"]
        == generation["selected_candidate"]
        == "CANDIDATE_5",
        "Incorrect candidate."
    )

    require(
        digest(ROOT / history["compatibility_report"])
        == history["compatibility_report_sha256"]
        == generation["source_compatibility_sha256"],
        "Compatibility report hash mismatch."
    )

    require(
        digest(ROOT / baseline["quality_report"])
        == baseline["quality_report_sha256"],
        "Original quality report hash mismatch."
    )

    print("Candidate provenance verification: PASS")

    # ==========================================
    # 2. VERIFY ORIGINAL ACTIVE BASELINE
    # ==========================================

    original = original_loader.load_personalized_baseline(
        PID,
        verbose=False,
        require_active=True
    )

    require(
        original["baseline"]["baseline_version"] == "2.0",
        "Original baseline V2 is not active."
    )

    require(
        original["baseline_sha256"]
        == history["previous_baseline_sha256"]
        == generation["original_baseline_sha256"],
        "Original baseline hash mismatch."
    )

    original_config = original["configuration"]

    require(
        history["original_configuration"]
        == original_config,
        "Original configuration mismatch."
    )

    require(
        close(
            config["open_threshold"],
            original_config["open_threshold"] - 0.04
        ),
        "Unexpected open threshold."
    )

    require(
        config["closed_threshold"]
        == original_config["closed_threshold"],
        "Closed threshold was changed."
    )

    for name in [
        "max_transition_seconds",
        "max_frame_gap_seconds",
        "detector_version",
        "detector_source",
        "measurement_method",
        "camera_backend",
        "camera_resolution"
    ]:

        require(
            config[name] == original_config[name],
            f"Unexpected configuration change: {name}"
        )

    print("Original active baseline verification: PASS")
    print("Candidate threshold verification: PASS")

    # ==========================================
    # 3. INDEPENDENT RAW-DATA REPLAY
    # ==========================================

    stored_sessions = {
        item["session_id"]: item
        for item in baseline["session_features"]
    }

    require(
        set(stored_sessions) == set(baseline["session_ids"]),
        "Stored session inventory mismatch."
    )

    replayed_sessions = []

    feature_checks = 0
    observation_checks = 0
    event_checks = 0

    for number, session_id in enumerate(
        baseline["session_ids"], start=1
    ):

        replayed = replay_session(
            session_id,
            config
        )

        stored = stored_sessions[session_id]

        for name in FEATURES:

            require(
                close(
                    replayed["features"][name],
                    stored["features"][name]
                ),
                f"Session {number}: feature mismatch: {name}"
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
                f"Session {number}: event mismatch: {name}"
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
                f"Session {number}: observation mismatch: {name}"
            )

            observation_checks += 1

        require(
            replayed["observation"]["time_coverage_percent"]
            >= 90.0
            and replayed["observation"]["known_state_coverage_percent"]
            >= 90.0,
            f"Session {number}: coverage failed."
        )

        require(
            replayed["prolonged_closures"] == 0,
            f"Session {number}: unexpected prolonged closure."
        )

        replayed_sessions.append(replayed)

        print(
            f"\nSession {number}: PASS"
        )

        print(
            "  Short candidates:",
            replayed["blink_candidates"]
        )

        print(
            "  Rejected events:",
            replayed["rejected_events"]
        )

        print(
            "  Known-state coverage:",
            round(
                replayed["observation"]
                ["known_state_coverage_percent"],
                4
            )
        )

    print(
        "\nIndependent feature checks:",
        f"{feature_checks}/24"
    )

    print(
        "Independent observation checks:",
        f"{observation_checks}/21"
    )

    print(
        "Independent event checks:",
        f"{event_checks}/21"
    )

    # ==========================================
    # 4. RECOMPUTE BASELINE STATISTICS
    # ==========================================

    stats_checks = 0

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
            stored["sample_count"] == 3,
            f"Incorrect sample count: {name}"
        )

        require(
            stored["unit"]
            == original["statistics"][name]["unit"],
            f"Incorrect feature unit: {name}"
        )

        require(
            stored["zero_variance"]
            == (calculated["standard_deviation"] == 0),
            f"Zero variance mismatch: {name}"
        )

        require(
            len(stored["session_values"]) == 3
            and all(
                close(a, b)
                for a, b in zip(
                    values,
                    stored["session_values"]
                )
            ),
            f"Session values mismatch: {name}"
        )

        for key, value in calculated.items():

            require(
                close(value, stored[key]),
                f"Baseline statistic mismatch: {name}/{key}"
            )

            stats_checks += 1

    print(
        "Independent baseline statistics:",
        f"{stats_checks}/40 PASS"
    )

    # ==========================================
    # 5. VERIFY AGGREGATE VALUES
    # ==========================================

    aggregates = {

        "total_valid_frames":
            sum(
                s["valid_frames"]
                for s in replayed_sessions
            ),

        "total_blink_candidates":
            sum(
                s["blink_candidates"]
                for s in replayed_sessions
            ),

        "total_complete_events":
            sum(
                s["complete_events"]
                for s in replayed_sessions
            ),

        "total_rejected_events":
            sum(
                s["rejected_events"]
                for s in replayed_sessions
            ),

        "total_valid_observation_seconds":
            sum(
                s["observation"]
                ["valid_observation_seconds"]
                for s in replayed_sessions
            ),

        "minimum_known_state_coverage":
            min(
                s["observation"]
                ["known_state_coverage_percent"]
                for s in replayed_sessions
            )
    }

    aggregates["pooled_blink_rate"] = (
        aggregates["total_blink_candidates"]
        / (
            aggregates["total_valid_observation_seconds"]
            / 60
        )
    )

    aggregates["pooled_rejection_percent"] = (
        100 * aggregates["total_rejected_events"]
        / (
            aggregates["total_complete_events"]
            + aggregates["total_rejected_events"]
        )
    )

    for name, value in aggregates.items():

        require(
            close(value, baseline[name]),
            f"Aggregate mismatch: {name}"
        )

    print("Aggregate verification: 8/8 PASS")

    # ==========================================
    # 6. DEVIATION ENGINE COMPATIBILITY
    # ==========================================

    runtime_data = dict(original)

    runtime_data.update({

        "baseline": baseline,

        "statistics": baseline["baseline_statistics"],

        "configuration": config,

        "baseline_path": str(V3_FILE),

        "baseline_sha256": digest(V3_FILE),

        "baseline_version": "3.0",

        "baseline_activated": False,

        "zero_variance_features":
            baseline["zero_variance_features"],

        "reference_duration_seconds": 300
    })

    reference_features = {

        name: baseline["baseline_statistics"][name]["mean"]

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

    for name, result in comparison["feature_results"].items():

        require(
            close(result["difference"], 0),
            f"Reference deviation mismatch: {name}"
        )

    print("Deviation engine compatibility: PASS")

    # ==========================================
    # 7. FINAL INTEGRITY AND REPORT
    # ==========================================

    verify_hashes(protected)

    require(
        read_json(PROFILE_FILE) == profile,
        "Participant profile changed."
    )

    stamp = datetime.now().strftime(
        "%Y%m%d_%H%M%S_%f"
    )

    RESULTS.mkdir(
        parents=True,
        exist_ok=True
    )

    report_path = (
        RESULTS
        / f"independent_baseline_v3_verification_{stamp}.json"
    )

    report = {

        "participant_id": PID,

        "baseline_version": "3.0",

        "baseline_file":
            V3_FILE.relative_to(ROOT).as_posix(),

        "baseline_sha256": digest(V3_FILE),

        "generation_report":
            GENERATION_REPORT.relative_to(ROOT).as_posix(),

        "generation_report_sha256":
            digest(GENERATION_REPORT),

        "configuration": config,

        "session_ids": baseline["session_ids"],

        "replayed_sessions": replayed_sessions,

        "aggregates": aggregates,

        "feature_checks_passed": feature_checks,

        "observation_checks_passed": observation_checks,

        "event_checks_passed": event_checks,

        "statistical_checks_passed": stats_checks,

        "aggregate_checks_passed": len(aggregates),

        "deviation_engine_compatible": True,

        "protected_files_verified": len(protected),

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

    with report_path.open(
        "x", encoding="utf-8"
    ) as file:

        json.dump(
            report,
            file,
            indent=2,
            allow_nan=False
        )

    print("\n" + "=" * 70)
    print("FINAL INDEPENDENT VERIFICATION SUMMARY")
    print("=" * 70)

    print("Participant:", PID)
    print("Candidate baseline version: 3.0")
    print("Independent raw-data sessions: 3/3")
    print("Feature checks: 24/24")
    print("Observation checks: 21/21")
    print("Event checks: 21/21")
    print("Statistical checks: 40/40")
    print("Aggregate checks: 8/8")
    print("Deviation engine compatibility: PASS")
    print("Protected files verified:", len(protected))
    print("Protected files unchanged: True")
    print("Original V2 baseline preserved: True")
    print("Participant profile modified: False")
    print("New baseline activated: False")
    print("Webcam opened: False")

    print("\nVerification report:", report_path)

    print("\nINDEPENDENT BASELINE V3 VERIFICATION PASSED")
    print("EXPERIMENTAL RUNTIME INTEGRATION PENDING")


if __name__ == "__main__":

    main()
