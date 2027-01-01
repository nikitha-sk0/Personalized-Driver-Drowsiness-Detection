import json
import math
import hashlib
import statistics
import importlib

from copy import deepcopy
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

ORIGINAL_BASELINE_FILE = (
    PROFILE_DIR / "personalized_baseline.json"
)

REFINED_BASELINE_FILE = (
    PROFILE_DIR / "personalized_baseline_v2.json"
)

REPLAY_REPORT = (
    RESULTS
    / "baseline_detector_replay_P001_20261210_154527_416054.json"
)

ORIGINAL_DETECTOR = "33_corrected_blink_detector"

REFINED_DETECTOR = "50_refined_blink_detector"

TOLERANCE = 0.00000001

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

original_loader = importlib.import_module(
    "38_baseline_loading"
)

replay_module = importlib.import_module(
    "52_baseline_detector_replay"
)

original_detector = importlib.import_module(
    ORIGINAL_DETECTOR
)

refined_detector = importlib.import_module(
    REFINED_DETECTOR
)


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


def approximately_equal(first, second):

    return math.isclose(
        float(first),
        float(second),
        rel_tol=0,
        abs_tol=TOLERANCE
    )


def save_new_json(path, data):

    require(
        not path.exists(),
        f"Output already exists: {path}"
    )

    content = json.dumps(
        data,
        indent=4,
        allow_nan=False
    )

    with path.open(
        "x",
        encoding="utf-8"
    ) as file:

        file.write(content)


# ==========================================================
# 3. VERIFY ORIGINAL BASELINE
# ==========================================================

def verify_original_baseline():

    data = original_loader.load_personalized_baseline(
        PARTICIPANT_ID,
        verbose=False
    )

    profile = data["profile"]

    baseline = data["baseline"]

    require(
        Path(data["baseline_path"]).resolve()
        == ORIGINAL_BASELINE_FILE.resolve(),
        "Original baseline is not the active baseline."
    )

    require(
        baseline["baseline_version"] == "1.0",
        "Unexpected original baseline version."
    )

    require(
        baseline["configuration"]["detector_version"]
        == ORIGINAL_DETECTOR,
        "Unexpected original detector."
    )

    require(
        profile["baseline_recording_protocol_confirmed"]
        is True,
        "Baseline recording protocol not confirmed."
    )

    print("[PASS] Original baseline verified.")
    print("[PASS] Original participant profile verified.")

    return profile, baseline


# ==========================================================
# 4. VERIFY PROGRAM 52 REPLAY REPORT
# ==========================================================

def verify_replay_report(profile, baseline):

    report = load_json(REPLAY_REPORT)

    checks = {

        "participant_identity":
            report["participant_id"] == PARTICIPANT_ID,

        "session_identity":
            report["session_ids"] == baseline["session_ids"],

        "original_detector_version":
            report["original_detector_version"] == "1.0",

        "refined_detector_version":
            report["refined_detector_version"] == "2.0",

        "configuration_matches":
            report["configuration"] == baseline["configuration"],

        "technical_checks_passed":
            report["technical_checks_passed"] is True,

        "original_statistics_reproduced":
            report["stored_statistics_reproduced"] is True,

        "correct_recommendation":
            report["compatibility_recommendation"]
            == "REVIEW_AND_REGENERATE_BASELINE",

        "no_unexpected_prolonged_closures":
            report["refined_baseline_prolonged_closures"] == 0,

        "original_baseline_preserved":
            report["baseline_modified"] is False,

        "original_profile_preserved":
            report["profile_modified"] is False,

        "all_recordings_verified":
            len(report["session_results"])
            == profile["completed_sessions"]
            and all(
                session["all_checks_passed"]
                for session in report["session_results"]
            )
    }

    print("\n--- REPLAY REPORT VERIFICATION ---")

    for name, passed in checks.items():

        print(
            f"[{'PASS' if passed else 'FAIL'}] {name}"
        )

    require(
        all(checks.values()),
        "Replay report verification failed."
    )

    require(
        all(report["file_integrity"].values()),
        "Program 52 reported modified protected files."
    )

    return report


# ==========================================================
# 5. INDEPENDENTLY REPLAY BASELINE RECORDINGS
# ==========================================================

def regenerate_session_features(
    profile,
    baseline,
    report
):

    config = baseline["configuration"]

    quality = load_json(
        PROJECT / baseline["quality_report"]
    )

    quality_reports = {
        item["session_id"]: item
        for item in quality["session_reports"]
    }

    session_features = []

    print("\n--- REFINED SESSION REGENERATION ---")

    for number, session_id in enumerate(
        baseline["session_ids"],
        start=1
    ):

        replay_module.verify_source_files(
            quality_reports[session_id]
        )

        frames = replay_module.load_csv(
            PROJECT / "logs"
            / f"synchronized_frames_{session_id}.csv"
        )

        refined_result = replay_module.replay_detector(
            refined_detector.BlinkDetector,
            frames,
            config
        )

        require(
            replay_module.replay_module.verify_event_timing(
                refined_result["events"]
            ),
            "Refined event timing verification failed."
        )

        extracted = replay_module.extract_features(
            refined_result["events"],
            refined_result["frames"],
            config,
            profile["session_duration_seconds"]
        )

        saved_result = next(
            session
            for session in report["session_results"]
            if session["session_id"] == session_id
        )

        # Verify all eight recalculated features against
        # the full-precision Program 52 report.

        for name in FEATURES:

            require(
                approximately_equal(
                    extracted["features"][name],
                    saved_result["refined"]["features"][name]
                ),
                f"{session_id}: {name} replay mismatch."
            )

        require(
            refined_result["complete_events"]
            == saved_result["refined"]["complete_events"],
            "Refined event count mismatch."
        )

        require(
            refined_result["rejected_events"]
            == saved_result["refined"]["rejected_events"],
            "Refined rejection count mismatch."
        )

        require(
            extracted["prolonged_closures"] == 0,
            "Unexpected prolonged baseline closure."
        )

        observation = extracted["observation"]

        require(
            observation["time_coverage_percent"]
            >= profile["minimum_time_coverage_percent"],
            "Insufficient valid observation coverage."
        )

        require(
            observation["known_state_coverage_percent"]
            >= profile["minimum_time_coverage_percent"],
            "Insufficient known-state coverage."
        )

        valid_frames = sum(
            replay_module.baseline_module.valid_frame(row)
            for row in frames
        )

        timestamps = [
            float(row["timestamp_seconds"])
            for row in frames
        ]

        median_interval = statistics.median(
            second - first
            for first, second in zip(
                timestamps,
                timestamps[1:]
            )
        )

        short_events = [
            event
            for event in refined_result["events"]
            if float(event["closed_eye_time"]) < 0.5
        ]

        subframe_durations = sum(
            float(event["closed_eye_time"])
            < median_interval
            for event in short_events
        )

        session = {

            "session_number": number,

            "session_id": session_id,

            "features": extracted["features"],

            "blink_candidates":
                extracted["blink_candidates"],

            "extended_closures":
                extracted["extended_closures"],

            "prolonged_closures":
                extracted["prolonged_closures"],

            "rejected_events":
                refined_result["rejected_events"],

            "valid_frames": valid_frames,

            "subframe_closed_durations":
                subframe_durations,

            "subframe_reference_interval_seconds":
                median_interval,

            "observation": observation,

            "recovered_reopenings":
                refined_result["recovered_reopenings"]
        }

        session_features.append(session)

        print(
            f"[PASS] Session {number}: "
            f"{session['blink_candidates']} blink candidates, "
            f"{session['rejected_events']} rejected events."
        )

    return session_features


# ==========================================================
# 6. CALCULATE REFINED BASELINE STATISTICS
# ==========================================================

def calculate_statistics(session_features, report):

    baseline_statistics = {}

    print("\n--- INDEPENDENT STATISTICS VERIFICATION ---")

    for name, unit in FEATURES.items():

        values = [
            session["features"][name]
            for session in session_features
        ]

        mean = statistics.mean(values)

        standard_deviation = statistics.stdev(values)

        feature_data = {

            "unit": unit,

            "mean": mean,

            "standard_deviation": standard_deviation,

            "median": statistics.median(values),

            "minimum": min(values),

            "maximum": max(values),

            "session_values": values,

            "sample_count": len(values),

            "zero_variance": standard_deviation == 0
        }

        expected = report[
            "statistics_comparison"
        ][name]["refined"]

        for key in [
            "mean",
            "standard_deviation",
            "median",
            "minimum",
            "maximum"
        ]:

            require(
                approximately_equal(
                    feature_data[key],
                    expected[key]
                ),
                f"{name}: {key} verification failed."
            )

        # Reuse the original loader's independent
        # individual-feature validation function.

        original_loader.validate_feature(
            name,
            feature_data,
            unit,
            len(session_features)
        )

        baseline_statistics[name] = feature_data

        print(f"[PASS] {name}")

    return baseline_statistics


# ==========================================================
# 7. BUILD VERSION 2 BASELINE
# ==========================================================

def build_refined_baseline(
    original_baseline,
    session_features,
    baseline_statistics
):

    # Preserve original schema and feature definitions.

    baseline = deepcopy(original_baseline)

    baseline["baseline_version"] = "2.0"

    baseline["baseline_status"] = "PROVISIONAL"

    baseline["activation_status"] = (
        "PENDING_INDEPENDENT_LOADING_VERIFICATION"
    )

    baseline["generated_at"] = (
        datetime.now().isoformat()
    )

    baseline["configuration"][
        "detector_version"
    ] = REFINED_DETECTOR

    baseline["configuration"][
        "validation_status"
    ] = "PROVISIONAL_OFFLINE_REPLAY_VERIFIED"

    baseline["configuration"][
        "validation_session_id"
    ] = "20261210_151746_473947"

    baseline["baseline_statistics"] = (
        baseline_statistics
    )

    baseline["session_features"] = session_features

    baseline["session_count"] = len(session_features)

    baseline["feature_count"] = len(FEATURES)

    baseline["total_valid_frames"] = sum(
        session["valid_frames"]
        for session in session_features
    )

    baseline["total_blink_candidates"] = sum(
        session["blink_candidates"]
        for session in session_features
    )

    baseline["total_valid_observation_seconds"] = sum(
        session["observation"]["valid_observation_seconds"]
        for session in session_features
    )

    baseline["pooled_blink_rate"] = (
        baseline["total_blink_candidates"]
        / (
            baseline["total_valid_observation_seconds"]
            / 60
        )
    )

    baseline["subframe_closed_duration_estimates"] = sum(
        session["subframe_closed_durations"]
        for session in session_features
    )

    baseline["zero_variance_features"] = [
        name
        for name, data in baseline_statistics.items()
        if data["zero_variance"]
    ]

    baseline["feature_definitions"][
        "closed_eye_time"
    ] = (
        "Mean hysteresis-defined closed duration "
        "of short closure candidates. Brief unsuccessful "
        "reopening transitions may be included."
    )

    baseline["clinical_validation"] = False

    baseline["driving_validation"] = False

    baseline["event_level_ground_truth_available"] = False

    baseline["version_history"] = {

        "previous_baseline_version": "1.0",

        "previous_baseline_file": str(
            ORIGINAL_BASELINE_FILE.relative_to(PROJECT)
        ),

        "previous_baseline_sha256":
            file_hash(ORIGINAL_BASELINE_FILE),

        "previous_detector": ORIGINAL_DETECTOR,

        "refined_detector": REFINED_DETECTOR,

        "refined_detector_sha256": file_hash(
            PROJECT / "src"
            / "50_refined_blink_detector.py"
        ),

        "replay_report": str(
            REPLAY_REPORT.relative_to(PROJECT)
        ),

        "replay_report_sha256":
            file_hash(REPLAY_REPORT),

        "original_recordings_reused": True,

        "calibration_changed": False,

        "thresholds_changed": False,

        "new_recordings_collected": False
    }

    baseline["limitations"] = list(
        original_baseline["limitations"]
    ) + [

        "Refined detector evaluated using synthetic tests "
        "and offline recorded-data replay.",

        "Recovered blink candidates lack independent "
        "event-level annotations.",

        "Brief unsuccessful reopening transitions may "
        "be included in event-level closed duration.",

        "Subframe closed-duration counts use the median "
        "recorded frame interval.",

        "Live compatibility with the refined detector "
        "requires additional verification."
    ]

    return baseline


# ==========================================================
# 8. DISPLAY BASELINE COMPARISON
# ==========================================================

def display_comparison(original, refined):

    print("\n" + "=" * 75)

    print("PERSONALIZED BASELINE V1 VS V2")

    print("=" * 75)

    print(
        f"{'Parameter':25s}"
        f"{'V1 mean':>12s}"
        f"{'V2 mean':>12s}"
        f"{'V2 SD':>12s}"
    )

    print("-" * 65)

    for name in FEATURES:

        old = original["baseline_statistics"][name]

        new = refined["baseline_statistics"][name]

        print(
            f"{name:25s}"
            f"{old['mean']:12.6f}"
            f"{new['mean']:12.6f}"
            f"{new['standard_deviation']:12.6f}"
        )

    print("\n--- BASELINE SUMMARY ---")

    print(
        "Valid frames:",
        refined["total_valid_frames"]
    )

    print(
        "Blink candidates:",
        original["total_blink_candidates"],
        "->",
        refined["total_blink_candidates"]
    )

    print(
        "Valid observation seconds:",
        refined["total_valid_observation_seconds"]
    )

    print(
        "Pooled blink rate:",
        refined["pooled_blink_rate"]
    )

    print(
        "Zero-variance features:",
        refined["zero_variance_features"]
    )

    print(
        "Subframe closed-duration estimates:",
        refined["subframe_closed_duration_estimates"]
    )


# ==========================================================
# 9. MAIN PROGRAM
# ==========================================================

def main():

    print("=" * 65)

    print("PERSONALIZED BASELINE V2 GENERATION")

    print("=" * 65)

    print("Participant:", PARTICIPANT_ID)

    print("Original baseline version: 1.0")

    print("New baseline version: 2.0")

    print("Webcam required: No")

    require(
        not REFINED_BASELINE_FILE.exists(),
        "Baseline V2 already exists. "
        "Do not overwrite it automatically."
    )

    profile, original_baseline = (
        verify_original_baseline()
    )

    replay_report = verify_replay_report(
        profile,
        original_baseline
    )

    # Protect all files verified by Program 52.

    protected_files = [
        Path(path)
        for path in replay_report["file_integrity"]
    ]

    protected_files.extend([
        PROFILE_FILE,
        ORIGINAL_BASELINE_FILE,
        REPLAY_REPORT,
        PROJECT / "src" / "38_baseline_loading.py",
        PROJECT / "src" / "52_baseline_detector_replay.py"
    ])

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

    session_features = regenerate_session_features(
        profile,
        original_baseline,
        replay_report
    )

    baseline_statistics = calculate_statistics(
        session_features,
        replay_report
    )

    refined_baseline = build_refined_baseline(
        original_baseline,
        session_features,
        baseline_statistics
    )

    require(
        refined_baseline["total_valid_frames"] == 27175,
        "Unexpected valid frame count."
    )

    require(
        refined_baseline["total_blink_candidates"] == 211,
        "Unexpected refined blink count."
    )

    require(
        refined_baseline["zero_variance_features"]
        == ["long_closure_count"],
        "Unexpected zero-variance parameters."
    )

    require(
        refined_baseline["session_ids"]
        == original_baseline["session_ids"],
        "Baseline session identities changed."
    )

    for key in [
        "open_threshold",
        "closed_threshold",
        "max_transition_seconds",
        "max_frame_gap_seconds"
    ]:

        require(
            refined_baseline["configuration"][key]
            == original_baseline["configuration"][key],
            f"Unexpected configuration change: {key}"
        )

    display_comparison(
        original_baseline,
        refined_baseline
    )

    integrity = {
        str(path): (
            before_hashes[str(path)]
            == file_hash(path)
        )
        for path in protected_files
    }

    require(
        all(integrity.values()),
        "Protected file integrity verification failed."
    )

    # Save new baseline without activating it.

    save_new_json(
        REFINED_BASELINE_FILE,
        refined_baseline
    )

    saved_baseline = load_json(
        REFINED_BASELINE_FILE
    )

    require(
        saved_baseline == refined_baseline,
        "Saved baseline reload verification failed."
    )

    final_integrity = {
        str(path): (
            before_hashes[str(path)]
            == file_hash(path)
        )
        for path in protected_files
    }

    require(
        all(final_integrity.values()),
        "Protected files changed during generation."
    )

    report = {

        "participant_id": PARTICIPANT_ID,

        "generated_at":
            datetime.now().isoformat(),

        "baseline_generation_successful": True,

        "original_baseline_version": "1.0",

        "refined_baseline_version": "2.0",

        "original_baseline_file": str(
            ORIGINAL_BASELINE_FILE.relative_to(PROJECT)
        ),

        "refined_baseline_file": str(
            REFINED_BASELINE_FILE.relative_to(PROJECT)
        ),

        "refined_baseline_sha256":
            file_hash(REFINED_BASELINE_FILE),

        "replay_report": str(
            REPLAY_REPORT.relative_to(PROJECT)
        ),

        "replay_report_sha256":
            file_hash(REPLAY_REPORT),

        "session_count":
            refined_baseline["session_count"],

        "feature_count":
            refined_baseline["feature_count"],

        "total_valid_frames":
            refined_baseline["total_valid_frames"],

        "total_blink_candidates":
            refined_baseline["total_blink_candidates"],

        "statistics":
            refined_baseline["baseline_statistics"],

        "protected_files_unchanged":
            all(final_integrity.values()),

        "file_integrity": final_integrity,

        "original_baseline_modified": False,

        "profile_modified": False,

        "calibration_modified": False,

        "baseline_activated": False,

        "independent_loading_verification_pending": True,

        "clinical_validation": False,

        "driving_validation": False
    }

    timestamp = datetime.now().strftime(
        "%Y%m%d_%H%M%S_%f"
    )

    report_path = (
        RESULTS
        / f"refined_baseline_generation_P001_{timestamp}.json"
    )

    save_new_json(report_path, report)

    print("\n--- FINAL VERIFICATION ---")

    print("[PASS] Three refined sessions reproduced.")

    print("[PASS] All eight statistics verified.")

    print("[PASS] New baseline saved and reloaded.")

    print("[PASS] Original files preserved.")

    print("\nRefined baseline:", REFINED_BASELINE_FILE)

    print("Generation report:", report_path)

    print("Original baseline modified: No")

    print("Participant profile modified: No")

    print("Calibration modified: No")

    print("Baseline V2 activated: No")

    print("Webcam opened: No")

    print("\nBASELINE V2 GENERATION COMPLETED SUCCESSFULLY")

    print(
        "NEXT STEP: Independent V2 baseline loading."
    )


if __name__ == "__main__":

    main()
#python -m py_compile src/53_refined_baseline_generation.py
#python src/53_refined_baseline_generation.py