
import csv
import json
import math
import shutil
import hashlib
import statistics
from pathlib import Path
from datetime import datetime


# ==========================================================
# 1. PROJECT CONFIGURATION
# ==========================================================

PROJECT = Path(__file__).resolve().parents[1]

BASELINE = PROJECT / "baseline"
LOGS = PROJECT / "logs"
RESULTS = PROJECT / "results"

PARTICIPANT_ID = "P001"

PROFILE_DIR = BASELINE / "profiles" / PARTICIPANT_ID

PROFILE_FILE = PROFILE_DIR / "profile.json"

BASELINE_FILE = PROFILE_DIR / "personalized_baseline.json"

EXPECTED_SESSIONS = [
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

SHORT_CLOSURE_LIMIT = 0.5
LONG_CLOSURE_LIMIT = 1.0

RESULTS.mkdir(parents=True, exist_ok=True)


# ==========================================================
# 2. HELPER FUNCTIONS
# ==========================================================

def load_json(path):

    with open(path, "r", encoding="utf-8") as file:
        return json.load(file)


def load_csv(path):

    with open(
        path,
        "r",
        encoding="utf-8-sig",
        newline=""
    ) as file:

        return list(csv.DictReader(file))


def save_json(path, data):

    temporary_path = path.with_suffix(".tmp")

    with open(
        temporary_path,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            data,
            file,
            indent=4,
            allow_nan=False
        )

    temporary_path.replace(path)


def file_hash(path):

    digest = hashlib.sha256()

    with open(path, "rb") as file:

        for block in iter(
            lambda: file.read(65536), b""
        ):

            digest.update(block)

    return digest.hexdigest()


def timestamp_now():

    return datetime.now().strftime(
        "%Y%m%d_%H%M%S_%f"
    )


def require(condition, message):

    if not condition:
        raise ValueError(message)


def valid_frame(row):

    try:

        return (
            row["valid_measurement"] == "1"
            and int(row["face_count"]) == 1
            and all(
                math.isfinite(float(row[key]))
                and float(row[key]) >= 0

                for key in [
                    "right_ear",
                    "left_ear",
                    "average_ear"
                ]
            )
        )

    except (ValueError, TypeError, KeyError):

        return False


# ==========================================================
# 3. VERIFY ACCEPTED PROFILE AND QUALITY REPORT
# ==========================================================

def verify_profile():

    profile = load_json(PROFILE_FILE)

    require(
        profile["participant_id"] == PARTICIPANT_ID,
        "Participant identity mismatch."
    )

    require(
        profile["consent_confirmed"] is True,
        "Participant consent not confirmed."
    )

    require(
        profile["baseline_status"] == "SESSIONS_VERIFIED",
        "Baseline sessions have not been verified."
    )

    require(
        profile["completed_sessions"] == 3,
        "Three accepted sessions are required."
    )

    require(
        profile["session_ids"] == EXPECTED_SESSIONS,
        "Unexpected baseline session IDs."
    )

    require(
        profile["baseline_recording_protocol_confirmed"]
        is True,
        "Recording protocol not confirmed."
    )

    require(
        profile.get("baseline_file") is None,
        "Profile already contains a baseline."
    )

    require(
        not BASELINE_FILE.exists(),
        "Baseline file already exists. Stopping."
    )

    quality_path = (
        PROJECT / profile["baseline_quality_report"]
    )

    quality_report = load_json(quality_path)

    require(
        quality_report["participant_id"] == PARTICIPANT_ID,
        "Quality report participant mismatch."
    )

    require(
        quality_report["calibration_session_id"]
        == profile["calibration_session_id"],
        "Quality report calibration mismatch."
    )

    require(
        quality_report["session_ids"] == EXPECTED_SESSIONS,
        "Quality report session mismatch."
    )

    require(
        quality_report["all_technical_checks_passed"] is True,
        "Technical quality verification incomplete."
    )

    require(
        quality_report["baseline_sessions_accepted"] is True,
        "Formal session acceptance incomplete."
    )

    require(
        quality_report["protocol_confirmed"] is True,
        "Quality report protocol confirmation missing."
    )

    calibration_path = (
        BASELINE
        / Path(profile["calibration_file"]).name
    )

    require(
        file_hash(calibration_path)
        == quality_report["original_calibration_sha256"],
        "Original calibration file has changed."
    )

    configuration = profile["baseline_configuration"]

    require(
        configuration["configuration"] == "higher",
        "Incorrect baseline configuration."
    )

    print("[PASS] Participant profile verified.")
    print("[PASS] Quality report verified.")
    print("[PASS] Original calibration preserved.")

    return profile, quality_report


# ==========================================================
# 4. VERIFY SOURCE FILE INTEGRITY
# ==========================================================

def verify_source_files(session_report):

    require(
        session_report["passed"] is True,
        "Session did not pass technical verification."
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
            f"Source file has changed: {filename}"
        )

    print("[PASS] Original source file hashes verified.")


# ==========================================================
# 5. CALCULATE PERCLOS PROXY
# ==========================================================

def calculate_perclos(
    frames,
    max_frame_gap,
    target_duration
):

    valid_time = 0.0
    closed_time = 0.0
    known_state_time = 0.0

    known_states = {
        "OPEN",
        "CLOSING",
        "CLOSED",
        "REOPENING"
    }

    for i in range(1, len(frames)):

        previous = frames[i - 1]
        current = frames[i]

        t1 = float(previous["timestamp_seconds"])
        t2 = float(current["timestamp_seconds"])

        gap = t2 - t1

        if gap <= 0 or gap > max_frame_gap:
            continue

        if not (
            valid_frame(previous)
            and valid_frame(current)
        ):
            continue

        valid_time += gap

        state = previous["current_state"]

        if state in known_states:

            known_state_time += gap

            if state == "CLOSED":
                closed_time += gap

    require(
        valid_time > 0,
        "No valid observation time."
    )

    require(
        known_state_time > 0,
        "No known eye-state observation time."
    )

    # Use known eye-state time as the denominator.
    # Unknown states are excluded.

    perclos = (
        closed_time / known_state_time
    ) * 100

    return {
        "perclos": perclos,
        "valid_observation_seconds": valid_time,
        "known_state_seconds": known_state_time,
        "unknown_state_seconds": (
            valid_time - known_state_time
        ),
        "closed_state_seconds": closed_time,
        "time_coverage_percent": (
            valid_time / target_duration * 100
        ),
        "known_state_coverage_percent": (
            known_state_time / target_duration * 100
        )
    }


# ==========================================================
# 6. EXTRACT EIGHT PARAMETERS FROM ONE SESSION
# ==========================================================

def extract_session(
    session_id,
    session_number,
    session_report,
    profile
):

    print("\n" + "=" * 65)
    print(f"EXTRACTING BASELINE SESSION {session_number}")
    print(f"Session ID: {session_id}")
    print("=" * 65)

    verify_source_files(session_report)

    metadata = load_json(
        LOGS / f"synchronized_session_{session_id}.json"
    )

    frames = load_csv(
        LOGS / f"synchronized_frames_{session_id}.csv"
    )

    events = load_csv(
        LOGS / f"blink_events_{session_id}.csv"
    )

    configuration = profile["baseline_configuration"]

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
        == configuration["configuration"],
        "Recording configuration mismatch."
    )

    for key in ["open_threshold", "closed_threshold"]:

        require(
            math.isclose(
                metadata[key],
                configuration[key],
                rel_tol=0,
                abs_tol=0.00000001
            ),
            f"Recording threshold mismatch: {key}"
        )

    require(
        len(events) == metadata["complete_events"],
        "Event count mismatch."
    )

    # ------------------------------------------------------
    # Classify closure events
    # ------------------------------------------------------

    blink_candidates = []
    extended_closures = []
    prolonged_closures = []

    for event in events:

        closed_duration = float(
            event["closed_eye_time"]
        )

        if closed_duration < SHORT_CLOSURE_LIMIT:

            blink_candidates.append(event)

        elif closed_duration < LONG_CLOSURE_LIMIT:

            extended_closures.append(event)

        else:

            prolonged_closures.append(event)

    require(
        len(blink_candidates) >= 2,
        "Insufficient blink candidates."
    )

    require(
        len(blink_candidates)
        == session_report["blink_candidates"],
        "Verified blink count mismatch."
    )

    require(
        len(prolonged_closures)
        == session_report["prolonged_closures"],
        "Verified prolonged closure count mismatch."
    )

    # ------------------------------------------------------
    # Extract blink timing values
    # ------------------------------------------------------

    blink_durations = [
        float(event["blink_duration"])
        for event in blink_candidates
    ]

    closing_times = [
        float(event["closing_time"])
        for event in blink_candidates
    ]

    reopening_times = [
        float(event["reopening_time"])
        for event in blink_candidates
    ]

    closed_times = [
        float(event["closed_eye_time"])
        for event in blink_candidates
    ]

    # ------------------------------------------------------
    # Calculate valid observation time and PERCLOS
    # ------------------------------------------------------

    perclos_result = calculate_perclos(
        frames,
        configuration["max_frame_gap_seconds"],
        profile["session_duration_seconds"]
    )

    valid_seconds = (
        perclos_result["valid_observation_seconds"]
    )

    valid_minutes = valid_seconds / 60

    minimum_coverage = (
        profile["minimum_time_coverage_percent"]
    )

    require(
        perclos_result["time_coverage_percent"]
        >= minimum_coverage,
        "Insufficient valid observation coverage."
    )

    require(
        perclos_result["known_state_coverage_percent"]
        >= minimum_coverage,
        "Insufficient known eye-state coverage."
    )

    require(
        math.isclose(
            valid_seconds,
            session_report["valid_observation_seconds"],
            rel_tol=0,
            abs_tol=0.01
        ),
        "Verified observation duration mismatch."
    )

    # ------------------------------------------------------
    # Calculate all eight features
    # ------------------------------------------------------

    features = {

        "blink_duration": statistics.mean(
            blink_durations
        ),

        "eye_closing_time": statistics.mean(
            closing_times
        ),

        "eye_reopening_time": statistics.mean(
            reopening_times
        ),

        "closed_eye_time": statistics.mean(
            closed_times
        ),

        "long_closure_count": len(
            prolonged_closures
        ),

        "blink_rate": (
            len(blink_candidates) / valid_minutes
        ),

        "blink_variability": statistics.pstdev(
            blink_durations
        ),

        "perclos": perclos_result["perclos"]
    }

    require(
        all(
            math.isfinite(value) and value >= 0
            for value in features.values()
        ),
        "Invalid feature value."
    )

    require(
        features["perclos"] <= 100,
        "Invalid PERCLOS value."
    )

    print("\n--- EIGHT PARAMETERS ---")

    for name, value in features.items():

        print(
            f"{name:25s}: "
            f"{value:.6f} {FEATURES[name]}"
        )

    print(
        "\nBlink candidates:",
        len(blink_candidates)
    )

    print(
        "Valid observation time:",
        round(valid_seconds, 4)
    )

    print(
        "Known eye-state coverage:",
        round(
            perclos_result[
                "known_state_coverage_percent"
            ],
            4
        ),
        "%"
    )

    return {
        "session_number": session_number,
        "session_id": session_id,
        "features": features,
        "blink_candidates": len(blink_candidates),
        "extended_closures": len(extended_closures),
        "prolonged_closures": len(prolonged_closures),
        "rejected_events": metadata["rejected_events"],
        "valid_frames": metadata["valid_frames"],
        "subframe_closed_durations": (
            session_report["subframe_closed_durations"]
        ),
        "observation": perclos_result
    }


# ==========================================================
# 7. GENERATE PERSONALIZED REFERENCE STATISTICS
# ==========================================================

def calculate_baseline(session_results):

    baseline_statistics = {}

    for feature_name, unit in FEATURES.items():

        values = [

            session["features"][feature_name]

            for session in session_results
        ]

        mean_value = statistics.mean(values)

        # Sample standard deviation across sessions.

        std_value = statistics.stdev(values)

        baseline_statistics[feature_name] = {
            "unit": unit,
            "mean": mean_value,
            "standard_deviation": std_value,
            "median": statistics.median(values),
            "minimum": min(values),
            "maximum": max(values),
            "session_values": values,
            "sample_count": len(values),
            "zero_variance": std_value == 0
        }

    return baseline_statistics


# ==========================================================
# 8. SAVE SESSION FEATURES AS CSV
# ==========================================================

def save_session_csv(path, session_results):

    fieldnames = [
        "session_number",
        "session_id",
        *FEATURES.keys()
    ]

    with open(
        path,
        "w",
        encoding="utf-8",
        newline=""
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames
        )

        writer.writeheader()

        for session in session_results:

            row = {
                "session_number": (
                    session["session_number"]
                ),
                "session_id": session["session_id"]
            }

            row.update(session["features"])

            writer.writerow(row)


# ==========================================================
# 9. SAVE BASELINE STATISTICS AS CSV
# ==========================================================

def save_baseline_csv(path, baseline_statistics):

    fieldnames = [
        "parameter",
        "unit",
        "mean",
        "standard_deviation",
        "median",
        "minimum",
        "maximum",
        "sample_count",
        "zero_variance"
    ]

    with open(
        path,
        "w",
        encoding="utf-8",
        newline=""
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames
        )

        writer.writeheader()

        for name, values in (
            baseline_statistics.items()
        ):

            row = {
                "parameter": name
            }

            for key in fieldnames[1:]:

                row[key] = values[key]

            writer.writerow(row)


# ==========================================================
# 10. MAIN PROGRAM
# ==========================================================

def main():

    print("=" * 65)
    print("PERSONALIZED BASELINE GENERATION")
    print("=" * 65)

    print(f"Participant: {PARTICIPANT_ID}")
    print("Accepted sessions required: 3")
    print("Webcam required: No")

    profile, quality_report = verify_profile()

    original_profile = load_json(PROFILE_FILE)

    session_results = []

    reports = {
        report["session_id"]: report

        for report in quality_report["session_reports"]
    }

    for number, session_id in enumerate(
        EXPECTED_SESSIONS,
        start=1
    ):

        result = extract_session(
            session_id,
            number,
            reports[session_id],
            profile
        )

        session_results.append(result)

    # ------------------------------------------------------
    # Generate baseline reference statistics
    # ------------------------------------------------------

    baseline_statistics = calculate_baseline(
        session_results
    )

    total_blinks = sum(
        session["blink_candidates"]
        for session in session_results
    )

    total_frames = sum(
        session["valid_frames"]
        for session in session_results
    )

    total_observation_time = sum(

        session["observation"][
            "valid_observation_seconds"
        ]

        for session in session_results
    )

    total_subframe_estimates = sum(
        session["subframe_closed_durations"]
        for session in session_results
    )

    zero_variance_features = [

        name

        for name, values in baseline_statistics.items()

        if values["zero_variance"]
    ]

    baseline_data = {
        "participant_id": PARTICIPANT_ID,
        "baseline_version": "1.0",
        "baseline_status": "PROVISIONAL",
        "generated_at": datetime.now().isoformat(),
        "calibration_session_id": (
            profile["calibration_session_id"]
        ),
        "configuration": (
            profile["baseline_configuration"]
        ),
        "session_ids": EXPECTED_SESSIONS,
        "session_count": len(session_results),
        "session_duration_seconds": (
            profile["session_duration_seconds"]
        ),
        "total_valid_frames": total_frames,
        "total_blink_candidates": total_blinks,
        "total_valid_observation_seconds": (
            total_observation_time
        ),
        "pooled_blink_rate": (
            total_blinks
            / (total_observation_time / 60)
        ),
        "subframe_closed_duration_estimates": (
            total_subframe_estimates
        ),
        "feature_count": len(FEATURES),
        "baseline_statistics": baseline_statistics,
        "session_features": session_results,
        "zero_variance_features": zero_variance_features,
        "feature_definitions": {
            "blink_duration": (
                "Mean duration of short closure candidates."
            ),
            "eye_closing_time": (
                "Mean closing time of short candidates."
            ),
            "eye_reopening_time": (
                "Mean reopening time of short candidates."
            ),
            "closed_eye_time": (
                "Mean closed duration of short candidates."
            ),
            "long_closure_count": (
                "Completed events with closed duration "
                "of at least one second."
            ),
            "blink_rate": (
                "Short closure candidates per valid minute."
            ),
            "blink_variability": (
                "Population standard deviation of "
                "short candidate durations."
            ),
            "perclos": (
                "Percentage of known eye-state observation "
                "time classified CLOSED using the previous "
                "frame state. Ordinary blinks are included."
            )
        },
        "statistical_method": {
            "session_weighting": "equal",
            "between_session_standard_deviation": "sample",
            "within_session_blink_variability": "population"
        },
        "quality_report": (
            profile["baseline_quality_report"]
        ),
        "clinical_validation": False,
        "driving_validation": False,
        "event_level_ground_truth_available": False,
        "limitations": [
            "Only three recordings from one participant.",
            "Eye timing measurements are EAR-based estimates.",
            "Some durations are shorter than one frame interval.",
            "PERCLOS is an experimental proxy.",
            "Zero variance requires special deviation handling.",
            "Incomplete or rejected closure events may be missed.",
            "No clinical or real-driving validation."
        ]
    }

    print("\n" + "=" * 65)
    print("PERSONALIZED BASELINE STATISTICS")
    print("=" * 65)

    print(
        f"{'Parameter':25s}"
        f"{'Mean':>13s}"
        f"{'Std Dev':>13s}"
    )

    print("-" * 65)

    for name, values in baseline_statistics.items():

        print(
            f"{name:25s}"
            f"{values['mean']:13.6f}"
            f"{values['standard_deviation']:13.6f}"
        )

    print("\nTotal valid frames:", total_frames)
    print("Total blink candidates:", total_blinks)

    print(
        "Total valid observation seconds:",
        round(total_observation_time, 4)
    )

    print(
        "Subframe duration estimates:",
        total_subframe_estimates
    )

    print(
        "Zero variance features:",
        zero_variance_features
    )

    print("\nBaseline is provisional.")
    print("Not validated for actual driving.")

    # ------------------------------------------------------
    # Save output files
    # ------------------------------------------------------

    require(
        load_json(PROFILE_FILE) == original_profile,
        "Participant profile changed during generation."
    )

    require(
        not BASELINE_FILE.exists(),
        "Baseline file already exists."
    )

    # Recheck source files before saving.

    for session_id in EXPECTED_SESSIONS:

        verify_source_files(reports[session_id])

    session_csv = (
        RESULTS / f"baseline_session_features_{PARTICIPANT_ID}.csv"
    )

    statistics_csv = (
        RESULTS / f"baseline_statistics_{PARTICIPANT_ID}.csv"
    )

    backup_path = (
        PROFILE_DIR
        / f"profile_backup_{timestamp_now()}.json"
    )

    shutil.copy2(PROFILE_FILE, backup_path)

    save_session_csv(
        session_csv,
        session_results
    )

    save_baseline_csv(
        statistics_csv,
        baseline_statistics
    )

    save_json(BASELINE_FILE, baseline_data)

    # ------------------------------------------------------
    # Verify saved baseline
    # ------------------------------------------------------

    reloaded_baseline = load_json(BASELINE_FILE)

    require(
        reloaded_baseline == baseline_data,
        "Saved baseline verification failed."
    )

    print("[PASS] Saved baseline reloaded successfully.")

    # ------------------------------------------------------
    # Update participant profile
    # ------------------------------------------------------

    profile["baseline_status"] = "GENERATED_PROVISIONAL"

    profile["baseline_file"] = str(
        BASELINE_FILE.relative_to(PROJECT)
    )

    profile["baseline_generated_at"] = (
        datetime.now().isoformat()
    )

    profile["baseline_feature_count"] = len(FEATURES)

    profile["clinical_validation"] = False

    save_json(PROFILE_FILE, profile)

    print("\n" + "=" * 65)
    print("PERSONALIZED BASELINE GENERATED SUCCESSFULLY")
    print("=" * 65)

    print("Participant:", PARTICIPANT_ID)
    print("Accepted sessions: 3")
    print("Parameters generated: 8")
    print("Baseline status: GENERATED_PROVISIONAL")

    print(f"\nBaseline JSON: {BASELINE_FILE}")
    print(f"Session features CSV: {session_csv}")
    print(f"Baseline statistics CSV: {statistics_csv}")
    print(f"Profile backup: {backup_path}")
    print(f"Updated profile: {PROFILE_FILE}")

    print("\nOriginal recording files modified: No")
    print("Original calibration modified: No")

    print("\nNEXT STEP: Stage 17 - Deviation Detection")


if __name__ == "__main__":

    main()

#python -m py_compile src/37_personalized_baseline_generation.py
#python src/37_personalized_baseline_generation.py