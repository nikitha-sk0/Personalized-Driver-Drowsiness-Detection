import csv
import json
import math
import hashlib
import importlib

from pathlib import Path
from datetime import datetime

from participant_manager import (
    select_participant,
    get_participant_paths
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent

detector_module = importlib.import_module(
    "50_refined_blink_detector"
)

BlinkDetector = detector_module.BlinkDetector

EXPECTED_SHORT = 10
EXPECTED_LONG = 3
EXPECTED_TOTAL = 13


def read_json(path):
    with path.open(encoding="utf-8") as file:
        return json.load(file)


def file_hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def get_latest_session(participant_dir):

    directory = participant_dir / "controlled_validation"

    sessions = sorted(
        [
            path for path in directory.iterdir()
            if path.is_dir()
            and not path.is_symlink()
            and (path / "session_metadata.json").is_file()
        ],
        reverse=True
    )

    if not sessions:
        raise ValueError("No controlled sessions found.")

    return sessions[0]


def replay_frames(frames, open_threshold, closed_threshold):

    detector = BlinkDetector(
        open_threshold,
        closed_threshold,
        0.2,
        0.5
    )

    events = []

    for frame in frames:

        timestamp = float(frame["timestamp_seconds"])

        ear = None

        if (
            frame["valid_measurement"] == "1"
            and int(frame["face_count"]) == 1
        ):
            ear = float(frame["average_ear"])

        event = detector.update(ear, timestamp)

        if event is not None:
            events.append(event)

    detector.reset("SESSION_ENDED")

    short_count = 0
    extended_count = 0
    long_count = 0

    for event in events:

        closed = float(event["closed_eye_time"])

        if closed < 0.5:
            short_count += 1
        elif closed < 1.0:
            extended_count += 1
        else:
            long_count += 1

    count_error = (
        abs(short_count - EXPECTED_SHORT)
        + extended_count
        + abs(long_count - EXPECTED_LONG)
    )

    return {
        "open_threshold": open_threshold,
        "closed_threshold": closed_threshold,
        "complete_events": len(events),
        "short_closures": short_count,
        "extended_closures": extended_count,
        "long_closures": long_count,
        "recovered_reopenings": detector.recovered_reopenings,
        "count_error": count_error,
        "protocol_count_match": (
            short_count == EXPECTED_SHORT
            and extended_count == 0
            and long_count == EXPECTED_LONG
        )
    }


def main():

    participant_id, profile = select_participant()

    if profile["calibration_status"] != "PROVISIONAL":
        raise ValueError("Provisional calibration required.")

    if profile["completed_sessions"] != 0:
        raise ValueError("Baseline sessions already exist.")

    paths = get_participant_paths(participant_id)

    participant_dir = Path(paths["participant_dir"]).resolve()
    profile_path = Path(paths["profile_path"]).resolve()

    calibration_path = (
        PROJECT_ROOT / profile["calibration_file"]
    ).resolve()

    if calibration_path.parent != (
        participant_dir / "calibration"
    ).resolve():
        raise ValueError("Invalid calibration ownership path.")

    calibration = read_json(calibration_path)

    if calibration["participant_id"] != participant_id:
        raise ValueError("Calibration ownership mismatch.")

    session_dir = get_latest_session(participant_dir)

    metadata_path = session_dir / "session_metadata.json"
    frames_path = session_dir / "synchronized_frames.csv"
    events_path = session_dir / "blink_events.csv"

    reports = sorted(
        session_dir.glob("controlled_validation_report_*.json"),
        reverse=True
    )

    if not reports:
        raise ValueError("Run Program 66 first.")

    validation = read_json(reports[0])
    metadata = read_json(metadata_path)

    if validation["data_validation_passed"] is not True:
        raise ValueError("Stored recording failed data validation.")

    if (
        validation["participant_id"] != participant_id
        or validation["session_id"] != session_dir.name
        or metadata["participant_id"] != participant_id
        or metadata["session_id"] != session_dir.name
    ):
        raise ValueError("Session ownership mismatch.")

    if metadata["calibration_sha256"] != file_hash(
        calibration_path
    ):
        raise ValueError("Calibration hash mismatch.")

    protected_files = [
        profile_path,
        calibration_path,
        metadata_path,
        frames_path,
        events_path,
        reports[0]
    ]

    original_hashes = {
        str(path): file_hash(path)
        for path in protected_files
    }

    with frames_path.open(
        encoding="utf-8",
        newline=""
    ) as file:
        frames = list(csv.DictReader(file))

    if len(frames) != metadata["total_frames"]:
        raise ValueError("Frame count mismatch.")

    open_median = float(calibration["open_ear_median"])
    closed_median = float(calibration["closed_ear_median"])

    ear_range = open_median - closed_median

    if not math.isfinite(ear_range) or ear_range < 0.05:
        raise ValueError("Invalid calibration EAR range.")

    configurations = [
        ("ORIGINAL", 0.80, 0.20),
        ("MODERATE_1", 0.70, 0.30),
        ("MODERATE_2", 0.65, 0.40),
        ("HIGHER_CLOSED", 0.65, 0.50),
        ("ALTERNATIVE_1", 0.75, 0.40),
        ("ALTERNATIVE_2", 0.75, 0.50),
        ("ALTERNATIVE_3", 0.70, 0.45),
        ("ALTERNATIVE_4", 0.60, 0.40)
    ]

    results = []

    print("\n" + "=" * 85)
    print("PERSONALIZED THRESHOLD ANALYSIS")
    print("=" * 85)

    print("Participant:", participant_id)
    print("Session:", session_dir.name)
    print("Frames:", len(frames))
    print("Detector version:", detector_module.DETECTOR_VERSION)

    for name, open_ratio, closed_ratio in configurations:

        if name == "ORIGINAL":

            open_threshold = float(
                calibration["open_threshold"]
            )

            closed_threshold = float(
                calibration["closed_threshold"]
            )

        else:

            open_threshold = (
                closed_median + open_ratio * ear_range
            )

            closed_threshold = (
                closed_median + closed_ratio * ear_range
            )

        if not 0 <= closed_threshold < open_threshold:
            raise ValueError("Invalid threshold configuration.")

        result = replay_frames(
            frames,
            open_threshold,
            closed_threshold
        )

        result["configuration"] = name
        result["open_ratio"] = open_ratio
        result["closed_ratio"] = closed_ratio

        results.append(result)

    print(
        f"\n{'Configuration':<20}"
        f"{'Open':>9}"
        f"{'Closed':>9}"
        f"{'Total':>7}"
        f"{'Short':>7}"
        f"{'Ext':>6}"
        f"{'Long':>7}"
        f"{'Error':>7}"
    )

    print("-" * 85)

    for result in results:

        print(
            f"{result['configuration']:<20}"
            f"{result['open_threshold']:>9.4f}"
            f"{result['closed_threshold']:>9.4f}"
            f"{result['complete_events']:>7}"
            f"{result['short_closures']:>7}"
            f"{result['extended_closures']:>6}"
            f"{result['long_closures']:>7}"
            f"{result['count_error']:>7}"
        )

    original = results[0]

    original_replay_match = (
        original["complete_events"]
        == metadata["complete_events"]
        and original["short_closures"]
        == metadata["short_closure_candidates"]
        and original["extended_closures"]
        == metadata["extended_closures"]
        and original["long_closures"]
        == metadata["long_closures"]
    )

    best_error = min(
        result["count_error"]
        for result in results
    )

    candidates = [
        result for result in results
        if result["count_error"] == best_error
    ]

    integrity_passed = all(
        file_hash(Path(path)) == original_hash
        for path, original_hash in original_hashes.items()
    )

    if not integrity_passed:
        status = "INTEGRITY_CHECK_FAILED"

    elif not original_replay_match:
        status = "REPLAY_DISCREPANCY_REQUIRES_REVIEW"

    elif best_error == 0:
        status = "COUNT_MATCH_CANDIDATE_FOUND"

    else:
        status = "FURTHER_ANALYSIS_REQUIRED"

    report = {
        "participant_id": participant_id,
        "session_id": session_dir.name,
        "created_at": datetime.now().isoformat(),
        "detector_version": detector_module.DETECTOR_VERSION,
        "expected_short": EXPECTED_SHORT,
        "expected_long": EXPECTED_LONG,
        "expected_total": EXPECTED_TOTAL,
        "original_replay_match": original_replay_match,
        "configurations_tested": len(results),
        "results": results,
        "best_count_error": best_error,
        "candidate_configurations": candidates,
        "protected_files_unchanged": integrity_passed,
        "analysis_status": status,
        "thresholds_updated": False,
        "profile_updated": False,
        "independent_validation_required": True,
        "event_level_ground_truth_available": False,
        "baseline_eligible": False,
        "clinical_validation": False
    }

    report_path = session_dir / (
        "threshold_analysis_"
        + datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        + ".json"
    )

    with report_path.open("x", encoding="utf-8") as file:
        json.dump(report, file, indent=4, allow_nan=False)

    print("\n--- CONSOLIDATED RESULTS ---")

    print("Configurations tested:", len(results))
    print("Original replay match:", original_replay_match)
    print("Lowest count error:", best_error)

    print("\nCandidate configurations:")

    for candidate in candidates:
        print(
            candidate["configuration"],
            "| Open:", round(candidate["open_threshold"], 6),
            "| Closed:", round(candidate["closed_threshold"], 6),
            "| Count match:", candidate["protocol_count_match"]
        )

    print("\nProtected files unchanged:", integrity_passed)
    print("Analysis status:", status)
    print("Thresholds updated: False")
    print("Profile updated: False")
    print("Baseline eligible: False")
    print("Report:", report_path)

    print("=" * 85)


if __name__ == "__main__":

    try:
        main()

    except (
        ValueError,
        OSError,
        KeyError,
        TypeError,
        RuntimeError,
        AttributeError
    ) as error:

        print("\nERROR:", error)
        raise SystemExit(1)

    except KeyboardInterrupt:

        print("\nAnalysis cancelled.")
        raise SystemExit(1)


##python -m py_compile .\src\67_participant_threshold_analysis.py; if ($LASTEXITCODE -eq 0) { python .\src\67_participant_threshold_analysis.py }