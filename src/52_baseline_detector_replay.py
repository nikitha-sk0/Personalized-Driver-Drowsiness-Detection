import csv
import json
import math
import hashlib
import statistics
import importlib

from pathlib import Path
from datetime import datetime


# ==========================================
# 1. PROJECT CONFIGURATION
# ==========================================

PROJECT = Path(__file__).resolve().parent.parent

LOGS = PROJECT / "logs"
RESULTS = PROJECT / "results"

PARTICIPANT_ID = "P001"

PROFILE_DIR = (
    PROJECT / "baseline" / "profiles" / PARTICIPANT_ID
)

PROFILE_FILE = PROFILE_DIR / "profile.json"

BASELINE_FILE = (
    PROFILE_DIR / "personalized_baseline.json"
)

SESSION_IDS = [
    "20261210_131243_139597",
    "20261210_132022_991905",
    "20261210_132946_325311"
]

FEATURES = {
    "blink_duration": "seconds",
    "eye_closing_time": "seconds",
    "eye_reopening_time": "seconds",
    "closed_eye_time": "seconds",
    "long_closure_count": "count",
    "blink_rate": "blinks/minute",
    "blink_variability": "seconds",
    "perclos": "percent"
}

TIMING_TOLERANCE = 0.00001
FEATURE_TOLERANCE = 0.00001

original = importlib.import_module(
    "33_corrected_blink_detector"
)

refined = importlib.import_module(
    "50_refined_blink_detector"
)

replay_module = importlib.import_module(
    "51_refined_detector_replay"
)

baseline_module = importlib.import_module(
    "37_personalized_baseline_generation"
)


# ==========================================
# 2. HELPER FUNCTIONS
# ==========================================

def require(condition, message):

    if not condition:
        raise ValueError(message)


def load_json(path):

    return json.loads(
        path.read_text(encoding="utf-8-sig")
    )


def load_csv(path):

    with path.open(
        encoding="utf-8-sig",
        newline=""
    ) as file:

        return list(csv.DictReader(file))


def file_hash(path):

    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest()


def close_enough(first, second, tolerance):

    return math.isclose(
        float(first),
        float(second),
        rel_tol=0,
        abs_tol=tolerance
    )


# ==========================================
# 3. VERIFY EXISTING BASELINE
# ==========================================

def load_configuration():

    profile = load_json(PROFILE_FILE)

    baseline = load_json(BASELINE_FILE)

    require(
        profile["participant_id"] == PARTICIPANT_ID,
        "Profile participant mismatch."
    )

    require(
        baseline["participant_id"] == PARTICIPANT_ID,
        "Baseline participant mismatch."
    )

    require(
        profile["consent_confirmed"] is True,
        "Participant consent missing."
    )

    require(
        profile["baseline_status"]
        == "GENERATED_PROVISIONAL",
        "Unexpected baseline status."
    )

    require(
        baseline["session_ids"] == SESSION_IDS,
        "Baseline session IDs mismatch."
    )

    require(
        profile["session_ids"] == SESSION_IDS,
        "Profile session IDs mismatch."
    )

    config = baseline["configuration"]

    require(
        config == profile["baseline_configuration"],
        "Baseline configuration mismatch."
    )

    quality_path = (
        PROJECT / profile["baseline_quality_report"]
    )

    quality = load_json(quality_path)

    require(
        quality["participant_id"] == PARTICIPANT_ID,
        "Quality report participant mismatch."
    )

    require(
        quality["session_ids"] == SESSION_IDS,
        "Quality report session mismatch."
    )

    require(
        quality["all_technical_checks_passed"] is True,
        "Original quality verification incomplete."
    )

    require(
        quality["baseline_sessions_accepted"] is True,
        "Original baseline sessions not accepted."
    )

    require(
        quality["calibration_session_id"]
        == profile["calibration_session_id"]
        == baseline["calibration_session_id"],
        "Calibration session mismatch."
    )

    calibration_path = (
        PROJECT / "baseline"
        / Path(profile["calibration_file"]).name
    )

    require(
        file_hash(calibration_path)
        == quality["original_calibration_sha256"],
        "Original calibration hash mismatch."
    )

    print("[PASS] Existing baseline verified.")
    print("[PASS] Participant profile verified.")
    print("[PASS] Original quality report verified.")
    print("[PASS] Original calibration verified.")

    return (
        profile,
        baseline,
        config,
        quality,
        quality_path,
        calibration_path
    )


# ==========================================
# 4. VERIFY RECORDING FILES
# ==========================================

def verify_source_files(session_report):

    require(
        session_report["passed"] is True,
        "Session quality verification failed."
    )

    for filename, expected_hash in (
        session_report["source_file_hashes"].items()
    ):

        path = LOGS / filename

        require(
            path.is_file(),
            f"Missing source file: {filename}"
        )

        require(
            file_hash(path) == expected_hash,
            f"Source file changed: {filename}"
        )


# ==========================================
# 5. REPLAY ONE DETECTOR
# ==========================================

def replay_detector(
    detector_class,
    frames,
    config
):

    detector = detector_class(
        open_threshold=config["open_threshold"],
        closed_threshold=config["closed_threshold"],
        max_frame_gap=config["max_frame_gap_seconds"],
        max_transition_time=config[
            "max_transition_seconds"
        ]
    )

    events = []
    replayed_frames = []

    previous_time = None

    for row in frames:

        timestamp = float(
            row["timestamp_seconds"]
        )

        require(
            math.isfinite(timestamp),
            "Non-finite timestamp."
        )

        require(
            previous_time is None
            or timestamp > previous_time,
            "Frame timestamps are not increasing."
        )

        previous_time = timestamp

        ear = None

        if baseline_module.valid_frame(row):

            ear = float(row["average_ear"])

        event = detector.update(
            ear,
            timestamp
        )

        # Copy the original frame.
        # Do not modify the source recording.

        replayed_row = dict(row)

        replayed_row["current_state"] = (
            detector.state
        )

        replayed_frames.append(replayed_row)

        if event is not None:

            events.append(event)

    detector.reset()

    return {
        "events": events,
        "frames": replayed_frames,
        "complete_events": detector.blink_count,
        "rejected_events": detector.rejected_count,
        "rejection_reasons": dict(
            detector.rejection_reasons
        ),
        "recovered_reopenings": getattr(
            detector,
            "recovered_reopenings",
            0
        )
    }


# ==========================================
# 6. EXTRACT ALL EIGHT PARAMETERS
# ==========================================

def extract_features(
    events,
    frames,
    config,
    target_duration
):

    short, extended, prolonged = (
        replay_module.classify_events([
            {
                **event,
                "closed_eye_time": float(event["closed_eye_time"])
            }
            for event in events
        ])
    )

    require(
        len(short) >= 2,
        "Insufficient short blink candidates."
    )

    # Reuse the original Program 37
    # PERCLOS calculation.

    observation = (
        baseline_module.calculate_perclos(
            frames,
            config["max_frame_gap_seconds"],
            target_duration
        )
    )

    valid_seconds = observation[
        "valid_observation_seconds"
    ]

    durations = [
        float(event["blink_duration"])
        for event in short
    ]

    features = {

        "blink_duration":
            statistics.mean(durations),

        "eye_closing_time":
            statistics.mean(
                float(event["closing_time"])
                for event in short
            ),

        "eye_reopening_time":
            statistics.mean(
                float(event["reopening_time"])
                for event in short
            ),

        "closed_eye_time":
            statistics.mean(
                float(event["closed_eye_time"])
                for event in short
            ),

        "long_closure_count":
            len(prolonged),

        "blink_rate":
            len(short) / (valid_seconds / 60),

        "blink_variability":
            statistics.pstdev(durations),

        "perclos":
            observation["perclos"]
    }

    require(
        all(
            math.isfinite(value)
            and value >= 0
            for value in features.values()
        ),
        "Invalid feature value."
    )

    require(
        features["perclos"] <= 100,
        "Invalid PERCLOS proxy."
    )

    return {
        "features": features,
        "blink_candidates": len(short),
        "extended_closures": len(extended),
        "prolonged_closures": len(prolonged),
        "observation": observation
    }


# ==========================================
# 7. COMPARE SAVED AND REPLAYED EVENTS
# ==========================================

def compare_events(first, second):

    return replay_module.compare_with_saved_events(
        first,
        second
    )


def compare_features(first, second):

    comparisons = {}

    for name in FEATURES:

        old = first[name]
        new = second[name]

        difference = new - old

        comparisons[name] = {
            "original": old,
            "refined": new,
            "difference": difference,
            "percentage_change": (
                difference / old * 100
                if old != 0 else None
            ),
            "numerically_equivalent": close_enough(
                old,
                new,
                FEATURE_TOLERANCE
            )
        }

    return comparisons


# ==========================================
# 8. PROCESS ONE BASELINE SESSION
# ==========================================

def process_session(
    session_number,
    session_id,
    profile,
    baseline,
    config,
    quality_report
):

    print("\n" + "=" * 65)

    print(
        f"BASELINE SESSION {session_number}"
    )

    print("Session ID:", session_id)

    print("=" * 65)

    verify_source_files(quality_report)

    metadata = load_json(
        LOGS / f"synchronized_session_{session_id}.json"
    )

    frames = load_csv(
        LOGS / f"synchronized_frames_{session_id}.csv"
    )

    saved_events = load_csv(
        LOGS / f"blink_events_{session_id}.csv"
    )

    require(
        metadata["participant_id"] == PARTICIPANT_ID,
        "Recording participant mismatch."
    )

    require(
        metadata["calibration_session_id"]
        == profile["calibration_session_id"],
        "Recording calibration mismatch."
    )

    require(
        metadata["configuration"]
        == config["configuration"],
        "Recording configuration mismatch."
    )

    for key in [
        "open_threshold",
        "closed_threshold",
        "max_transition_seconds",
        "max_frame_gap_seconds"
    ]:

        require(
            close_enough(
                metadata[key],
                config[key],
                1e-8
            ),
            f"Configuration mismatch: {key}"
        )

    require(
        len(frames) == metadata["total_frames"],
        "Frame count mismatch."
    )

    require(
        len(saved_events)
        == metadata["complete_events"],
        "Saved event count mismatch."
    )

    target_duration = profile[
        "session_duration_seconds"
    ]

    # Original detector replay

    old = replay_detector(
        original.BlinkDetector,
        frames,
        config
    )

    # Refined detector replay

    new = replay_detector(
        refined.BlinkDetector,
        frames,
        config
    )

    # Recalculate original saved features
    # directly from the source files.

    saved_features = extract_features(
        saved_events,
        frames,
        config,
        target_duration
    )

    old_features = extract_features(
        old["events"],
        old["frames"],
        config,
        target_duration
    )

    new_features = extract_features(
        new["events"],
        new["frames"],
        config,
        target_duration
    )

    stored_session = next(
        item
        for item in baseline["session_features"]
        if item["session_id"] == session_id
    )

    # Verify the original stored baseline.

    stored_features_reproduced = all(
        close_enough(
            saved_features["features"][name],
            stored_session["features"][name],
            FEATURE_TOLERANCE
        )
        for name in FEATURES
    )

    # Verify original detector replay.

    original_events_reproduced = compare_events(
        old["events"],
        saved_events
    )

    original_states_match = all(
        saved["current_state"]
        == replayed["current_state"]
        for saved, replayed in zip(
            frames,
            old["frames"]
        )
    )

    original_features_reproduced = all(
        close_enough(
            old_features["features"][name],
            saved_features["features"][name],
            FEATURE_TOLERANCE
        )
        for name in FEATURES
    )

    minimum_coverage = profile[
        "minimum_time_coverage_percent"
    ]

    new_observation = new_features["observation"]

    checks = {

        "stored_features_reproduced":
            stored_features_reproduced,

        "original_events_reproduced":
            original_events_reproduced,

        "original_states_reproduced":
            original_states_match,

        "original_features_reproduced":
            original_features_reproduced,

        "original_rejection_count_reproduced":
            old["rejected_events"]
            == metadata["rejected_events"],

        "original_event_timing_valid":
            replay_module.verify_event_timing(
                old["events"]
            ),

        "refined_event_timing_valid":
            replay_module.verify_event_timing(
                new["events"]
            ),

        "refined_valid_time_coverage":
            new_observation[
                "time_coverage_percent"
            ] >= minimum_coverage,

        "refined_known_state_coverage":
            new_observation[
                "known_state_coverage_percent"
            ] >= minimum_coverage
    }

    comparisons = compare_features(
        old_features["features"],
        new_features["features"]
    )

    print("\n--- EVENT COMPARISON ---")

    print("Recorded frames:", len(frames))

    print(
        "Complete events:",
        old["complete_events"],
        "->",
        new["complete_events"]
    )

    print(
        "Rejected events:",
        old["rejected_events"],
        "->",
        new["rejected_events"]
    )

    print(
        "Short blink candidates:",
        old_features["blink_candidates"],
        "->",
        new_features["blink_candidates"]
    )

    print(
        "Prolonged closures:",
        old_features["prolonged_closures"],
        "->",
        new_features["prolonged_closures"]
    )

    print(
        "Recovered reopenings:",
        new["recovered_reopenings"]
    )

    print("\n--- EIGHT PARAMETER COMPARISON ---")

    print(
        f"{'Parameter':25s}"
        f"{'Original':>12s}"
        f"{'Refined':>12s}"
        f"{'Difference':>12s}"
    )

    print("-" * 65)

    for name, values in comparisons.items():

        print(
            f"{name:25s}"
            f"{values['original']:12.6f}"
            f"{values['refined']:12.6f}"
            f"{values['difference']:12.6f}"
        )

    print("\n--- VERIFICATION CHECKS ---")

    for name, passed in checks.items():

        status = "PASS" if passed else "FAIL"

        print(f"[{status}] {name}")

    same_events = compare_events(
        old["events"],
        new["events"]
    )

    same_states = all(
        first["current_state"]
        == second["current_state"]
        for first, second in zip(
            old["frames"],
            new["frames"]
        )
    )

    same_features = all(
        item["numerically_equivalent"]
        for item in comparisons.values()
    )

    return {
        "session_number": session_number,
        "session_id": session_id,
        "recorded_frames": len(frames),
        "original": {
            **old_features,
            "complete_events": old["complete_events"],
            "rejected_events": old["rejected_events"],
            "rejection_reasons": old[
                "rejection_reasons"
            ]
        },
        "refined": {
            **new_features,
            "complete_events": new["complete_events"],
            "rejected_events": new["rejected_events"],
            "rejection_reasons": new[
                "rejection_reasons"
            ],
            "recovered_reopenings": new[
                "recovered_reopenings"
            ]
        },
        "feature_comparisons": comparisons,
        "event_outputs_equivalent": same_events,
        "state_outputs_equivalent": same_states,
        "features_numerically_equivalent": same_features,
        "checks": checks,
        "all_checks_passed": all(checks.values())
    }


# ==========================================
# 9. CALCULATE REFERENCE STATISTICS
# ==========================================

def calculate_statistics(
    session_results,
    detector_version
):

    # Reuse Program 37's original baseline
    # statistics calculation.

    inputs = [
        {
            "features": session[
                detector_version
            ]["features"]
        }
        for session in session_results
    ]

    return baseline_module.calculate_baseline(
        inputs
    )


# ==========================================
# 10. SAVE COMPARISON CSV
# ==========================================

def save_comparison_csv(path, session_results):

    fields = [
        "session_number",
        "session_id",
        "parameter",
        "unit",
        "original",
        "refined",
        "difference",
        "percentage_change",
        "numerically_equivalent"
    ]

    with path.open(
        "w",
        encoding="utf-8",
        newline=""
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=fields
        )

        writer.writeheader()

        for session in session_results:

            for name, values in (
                session["feature_comparisons"].items()
            ):

                writer.writerow({
                    "session_number":
                        session["session_number"],

                    "session_id":
                        session["session_id"],

                    "parameter": name,

                    "unit": FEATURES[name],

                    **values
                })


# ==========================================
# 11. MAIN PROGRAM
# ==========================================

def main():

    print("=" * 65)

    print("PERSONALIZED BASELINE DETECTOR REPLAY")

    print("=" * 65)

    print("Participant:", PARTICIPANT_ID)
    print("Baseline sessions:", len(SESSION_IDS))
    print("Original detector: Program 33")
    print("Refined detector: Program 50")
    print("Webcam required: No")

    (
        profile,
        baseline,
        config,
        quality,
        quality_path,
        calibration_path
    ) = load_configuration()

    protected_files = [
        PROFILE_FILE,
        BASELINE_FILE,
        quality_path,
        calibration_path
    ]

    for number, filename in [
        (33, "33_corrected_blink_detector.py"),
        (37, "37_personalized_baseline_generation.py"),
        (50, "50_refined_blink_detector.py"),
        (51, "51_refined_detector_replay.py")
    ]:

        protected_files.append(
            PROJECT / "src" / filename
        )

    for session_id in SESSION_IDS:

        for prefix, extension in [
            ("synchronized_frames", "csv"),
            ("blink_events", "csv"),
            ("rejected_events", "csv"),
            ("synchronized_session", "json")
        ]:

            protected_files.append(
                LOGS
                / f"{prefix}_{session_id}.{extension}"
            )

    before_hashes = {
        str(path): file_hash(path)
        for path in protected_files
    }

    quality_reports = {
        item["session_id"]: item
        for item in quality["session_reports"]
    }

    session_results = []

    for number, session_id in enumerate(
        SESSION_IDS,
        start=1
    ):

        result = process_session(
            number,
            session_id,
            profile,
            baseline,
            config,
            quality_reports[session_id]
        )

        session_results.append(result)

    old_statistics = calculate_statistics(
        session_results,
        "original"
    )

    new_statistics = calculate_statistics(
        session_results,
        "refined"
    )

    print("\n" + "=" * 65)

    print("PERSONALIZED REFERENCE COMPARISON")

    print("=" * 65)

    print(
        f"{'Parameter':25s}"
        f"{'Old mean':>12s}"
        f"{'New mean':>12s}"
        f"{'Old SD':>12s}"
        f"{'New SD':>12s}"
    )

    print("-" * 73)

    stored_statistics_reproduced = True

    statistics_comparison = {}

    for name in FEATURES:

        old = old_statistics[name]
        new = new_statistics[name]

        stored = baseline[
            "baseline_statistics"
        ][name]

        for key in [
            "mean",
            "standard_deviation",
            "median",
            "minimum",
            "maximum"
        ]:

            if not close_enough(
                old[key],
                stored[key],
                FEATURE_TOLERANCE
            ):

                stored_statistics_reproduced = False

        statistics_comparison[name] = {
            "original": old,
            "refined": new,
            "mean_difference":
                new["mean"] - old["mean"],

            "standard_deviation_difference":
                new["standard_deviation"]
                - old["standard_deviation"]
        }

        print(
            f"{name:25s}"
            f"{old['mean']:12.6f}"
            f"{new['mean']:12.6f}"
            f"{old['standard_deviation']:12.6f}"
            f"{new['standard_deviation']:12.6f}"
        )

    all_sessions_passed = all(
        session["all_checks_passed"]
        for session in session_results
    )

    equivalent_features = sum(
        item["numerically_equivalent"]
        for session in session_results
        for item in session[
            "feature_comparisons"
        ].values()
    )

    total_features = len(SESSION_IDS) * len(FEATURES)

    equivalent_events = all(
        session["event_outputs_equivalent"]
        for session in session_results
    )

    equivalent_states = all(
        session["state_outputs_equivalent"]
        for session in session_results
    )

    unexpected_long_closures = sum(
        session["refined"]["prolonged_closures"]
        for session in session_results
    )

    integrity = {
        str(path): (
            before_hashes[str(path)]
            == file_hash(path)
        )
        for path in protected_files
    }

    files_unchanged = all(
        integrity.values()
    )

    technical_checks_passed = (
        all_sessions_passed
        and stored_statistics_reproduced
        and files_unchanged
    )

    # Conservative compatibility recommendation.
    # Do not modify the baseline automatically.

    if not technical_checks_passed:

        recommendation = (
            "STOP_REPLAY_VERIFICATION_FAILED"
        )

    elif unexpected_long_closures > 0:

        recommendation = (
            "REVIEW_RECOVERED_BASELINE_CLOSURES"
        )

    elif (
        equivalent_features == total_features
        and equivalent_events
        and equivalent_states
    ):

        recommendation = (
            "BASELINE_NUMERICALLY_COMPATIBLE"
        )

    else:

        recommendation = (
            "REVIEW_AND_REGENERATE_BASELINE"
        )

    print("\n--- FINAL REPLAY VERIFICATION ---")

    print(
        "Sessions passed:",
        sum(
            session["all_checks_passed"]
            for session in session_results
        ),
        "/",
        len(SESSION_IDS)
    )

    print(
        "Stored baseline statistics reproduced:",
        stored_statistics_reproduced
    )

    print(
        "Equivalent feature values:",
        equivalent_features,
        "/",
        total_features
    )

    print(
        "Equivalent event outputs:",
        equivalent_events
    )

    print(
        "Equivalent state outputs:",
        equivalent_states
    )

    print(
        "Refined baseline prolonged closures:",
        unexpected_long_closures
    )

    print(
        "Protected files unchanged:",
        files_unchanged
    )

    print(
        "Technical checks passed:",
        technical_checks_passed
    )

    print(
        "\nCompatibility recommendation:",
        recommendation
    )

    report = {
        "participant_id": PARTICIPANT_ID,
        "session_ids": SESSION_IDS,
        "original_detector_version": "1.0",
        "refined_detector_version": "2.0",
        "configuration": config,
        "session_results": session_results,
        "statistics_comparison":
            statistics_comparison,
        "stored_statistics_reproduced":
            stored_statistics_reproduced,
        "equivalent_feature_values":
            equivalent_features,
        "total_feature_values": total_features,
        "feature_tolerance": FEATURE_TOLERANCE,
        "timing_tolerance": TIMING_TOLERANCE,
        "event_outputs_equivalent":
            equivalent_events,
        "state_outputs_equivalent":
            equivalent_states,
        "refined_baseline_prolonged_closures":
            unexpected_long_closures,
        "technical_checks_passed":
            technical_checks_passed,
        "compatibility_recommendation":
            recommendation,
        "file_integrity": integrity,
        "baseline_modified": not integrity[
            str(BASELINE_FILE)
        ],
        "profile_modified": not integrity[
            str(PROFILE_FILE)
        ],
        "baseline_regenerated": False,
        "clinical_validation": False,
        "driving_validation": False,
        "event_level_ground_truth_available": False
    }

    RESULTS.mkdir(
        parents=True,
        exist_ok=True
    )

    timestamp = datetime.now().strftime(
        "%Y%m%d_%H%M%S_%f"
    )

    report_path = (
        RESULTS
        / f"baseline_detector_replay_P001_{timestamp}.json"
    )

    csv_path = (
        RESULTS
        / f"baseline_detector_comparison_P001_{timestamp}.csv"
    )

    report_path.write_text(
        json.dumps(
            report,
            indent=4,
            allow_nan=False
        ),
        encoding="utf-8"
    )

    save_comparison_csv(
        csv_path,
        session_results
    )

    print("\n--- OUTPUT FILES ---")

    print("Replay report:", report_path)

    print("Comparison CSV:", csv_path)

    print(
        "Baseline modified:",
        report["baseline_modified"]
    )

    print(
        "Profile modified:",
        report["profile_modified"]
    )

    print("Webcam opened: No")

    if not technical_checks_passed:

        raise RuntimeError(
            "Baseline replay verification failed. "
            "Inspect the report before proceeding."
        )

    print(
        "\nALL BASELINE REPLAY TECHNICAL CHECKS PASSED"
    )

    print(
        "NEXT STEP: Review baseline compatibility."
    )


if __name__ == "__main__":

    main()

#python -m py_compile src/52_baseline_detector_replay.py
#python src/52_baseline_detector_replay.py