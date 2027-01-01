import csv
import json
import math
import hashlib
import importlib

from pathlib import Path
from datetime import datetime
from statistics import mean


# ==========================================
# 1. PROJECT CONFIGURATION
# ==========================================

PROJECT = Path(__file__).resolve().parent.parent

LOGS = PROJECT / "logs" / "Audio_V1"
RESULTS = PROJECT / "results"

PARTICIPANT_ID = "P001"

SESSION_ID = "20261210_151746_473947"

FRAME_FILE = (
    LOGS
    / f"live_monitoring_frames_{SESSION_ID}.csv"
)

EVENT_FILE = (
    LOGS
    / f"live_monitoring_events_{SESSION_ID}.jsonl"
)

PROFILE_FILE = (
    PROJECT
    / "baseline"
    / "profiles"
    / PARTICIPANT_ID
    / "profile.json"
)

BASELINE_FILE = (
    PROJECT
    / "baseline"
    / "profiles"
    / PARTICIPANT_ID
    / "personalized_baseline.json"
)

original = importlib.import_module(
    "33_corrected_blink_detector"
)

refined = importlib.import_module(
    "50_refined_blink_detector"
)

TARGET_START = 328.0
TARGET_END = 340.0

SHORT_LIMIT = 0.50
LONG_LIMIT = 1.00

TIMING_TOLERANCE = 0.00001


# ==========================================
# 2. FILE INTEGRITY
# ==========================================

def file_hash(path):

    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest()


def load_json(path):

    return json.loads(
        path.read_text(encoding="utf-8")
    )


def load_jsonl(path):

    with path.open(
        encoding="utf-8-sig"
    ) as file:

        return [
            json.loads(line)
            for line in file
            if line.strip()
        ]


# ==========================================
# 3. LOAD CONFIGURATION
# ==========================================

def load_configuration():

    profile = load_json(PROFILE_FILE)
    baseline = load_json(BASELINE_FILE)

    if profile["participant_id"] != PARTICIPANT_ID:

        raise ValueError(
            "Participant profile mismatch."
        )

    if baseline["participant_id"] != PARTICIPANT_ID:

        raise ValueError(
            "Baseline participant mismatch."
        )

    config = baseline["configuration"]

    if config != profile["baseline_configuration"]:

        raise ValueError(
            "Baseline configuration mismatch."
        )

    return config


# ==========================================
# 4. LOAD RECORDED FRAMES
# ==========================================

def load_frames():

    with FRAME_FILE.open(
        newline="",
        encoding="utf-8-sig"
    ) as file:

        frames = list(
            csv.DictReader(file)
        )

    if not frames:

        raise ValueError(
            "Frame recording is empty."
        )

    previous_time = None

    for row in frames:

        timestamp = float(
            row["timestamp_seconds"]
        )

        if not math.isfinite(timestamp):

            raise ValueError(
                "Invalid frame timestamp."
            )

        if (
            previous_time is not None
            and timestamp <= previous_time
        ):

            raise ValueError(
                "Frame timestamps are not increasing."
            )

        previous_time = timestamp

    return frames


# ==========================================
# 5. REPLAY DETECTOR
# ==========================================

def replay(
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
    states = []
    rejections = []

    for row in frames:

        timestamp = float(
            row["timestamp_seconds"]
        )

        ear = None

        if (
            row["valid_measurement"] == "1"
            and row["face_count"] == "1"
            and row["average_ear"]
            and row.get("duplicate_image", "0") == "0"
        ):

            ear = float(row["average_ear"])

        previous_state = detector.state

        previous_rejections = (
            detector.rejection_reasons.copy()
        )

        event = detector.update(
            ear,
            timestamp
        )

        states.append({
            "timestamp": timestamp,
            "ear": ear,
            "state": detector.state
        })

        for reason, count in (
            detector.rejection_reasons.items()
        ):

            difference = (
                count
                - previous_rejections.get(reason, 0)
            )

            if difference > 0:

                rejections.append({
                    "timestamp": timestamp,
                    "ear": ear,
                    "previous_state": previous_state,
                    "new_state": detector.state,
                    "reason": reason,
                    "count": difference
                })

        if event is not None:

            events.append(event)

    detector.reset()

    return {
        "events": events,
        "states": states,
        "rejections": rejections,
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
# 6. EVENT CLASSIFICATION
# ==========================================

def classify_events(events):

    short = []
    extended = []
    prolonged = []

    for event in events:

        duration = event["closed_eye_time"]

        if duration < SHORT_LIMIT:

            short.append(event)

        elif duration < LONG_LIMIT:

            extended.append(event)

        else:

            prolonged.append(event)

    return short, extended, prolonged


# ==========================================
# 7. EVENT TIMING VERIFICATION
# ==========================================

def verify_event_timing(events):

    previous_end = None

    for event in events:

        t1 = event["start_time"]
        t2 = event["closed_start"]
        t3 = event["reopening_start"]
        t4 = event["end_time"]

        if not t1 <= t2 <= t3 <= t4:

            return False

        if t4 <= t1:

            return False

        if (
            previous_end is not None
            and t1 < previous_end - TIMING_TOLERANCE
        ):

            return False

        expected = {
            "closing_time": t2 - t1,
            "closed_eye_time": t3 - t2,
            "reopening_time": t4 - t3,
            "blink_duration": t4 - t1
        }

        for key, value in expected.items():

            if not math.isclose(
                event[key],
                value,
                rel_tol=0,
                abs_tol=TIMING_TOLERANCE
            ):

                return False

        previous_end = t4

    return True


# ==========================================
# 8. ORIGINAL LOG REPRODUCTION
# ==========================================

def compare_with_saved_events(
    replayed,
    saved
):

    if len(replayed) != len(saved):

        return False

    timing_fields = [
        "start_time",
        "closed_start",
        "reopening_start",
        "end_time",
        "closing_time",
        "closed_eye_time",
        "reopening_time",
        "blink_duration"
    ]

    for first, second in zip(
        replayed,
        saved
    ):

        for field in timing_fields:

            if not math.isclose(
                float(first[field]),
                float(second[field]),
                rel_tol=0,
                abs_tol=TIMING_TOLERANCE
            ):

                return False

    return True


# ==========================================
# 9. EYE-STATE COVERAGE AND PERCLOS
# ==========================================

def calculate_state_coverage(
    states,
    max_frame_gap
):

    valid_time = 0.0
    known_time = 0.0
    closed_time = 0.0

    known_states = {
        "OPEN",
        "CLOSING",
        "CLOSED",
        "REOPENING"
    }

    for previous, current in zip(
        states,
        states[1:]
    ):

        gap = (
            current["timestamp"]
            - previous["timestamp"]
        )

        if not 0 < gap <= max_frame_gap:

            continue

        if (
            previous["ear"] is None
            or current["ear"] is None
            or not math.isfinite(previous["ear"])
            or not math.isfinite(current["ear"])
        ):

            continue

        valid_time += gap

        if previous["state"] in known_states:

            known_time += gap

            if previous["state"] == "CLOSED":

                closed_time += gap

    return {
        "valid_observation_seconds": valid_time,
        "known_state_seconds": known_time,
        "unknown_state_seconds": (
            valid_time - known_time
        ),
        "known_state_coverage_percent": (
            100 * known_time / valid_time
            if valid_time else None
        ),
        "closed_state_seconds": closed_time,
        "perclos_proxy_percent": (
            100 * closed_time / known_time
            if known_time else None
        )
    }


# ==========================================
# 10. SUMMARIZE REPLAY
# ==========================================

def summarize(result, config):

    short, extended, prolonged = (
        classify_events(result["events"])
    )

    coverage = calculate_state_coverage(
        result["states"],
        config["max_frame_gap_seconds"]
    )

    def average(key):

        if not short:

            return None

        return mean(
            event[key]
            for event in short
        )

    return {
        "complete_events": result["complete_events"],
        "rejected_events": result["rejected_events"],
        "rejection_reasons": result["rejection_reasons"],
        "recovered_reopenings": result[
            "recovered_reopenings"
        ],
        "short_closure_candidates": len(short),
        "extended_closures": len(extended),
        "prolonged_closures": len(prolonged),
        "mean_short_blink_duration": average(
            "blink_duration"
        ),
        "mean_short_closing_time": average(
            "closing_time"
        ),
        "mean_short_reopening_time": average(
            "reopening_time"
        ),
        "mean_short_closed_eye_time": average(
            "closed_eye_time"
        ),
        "event_timing_valid": verify_event_timing(
            result["events"]
        ),
        "state_coverage": coverage
    }


# ==========================================
# 11. TARGET CLOSURE ANALYSIS
# ==========================================

def find_target_events(events):

    return [
        event
        for event in events
        if (
            event["start_time"] >= TARGET_START
            and event["end_time"] <= TARGET_END
            and event["closed_eye_time"] >= LONG_LIMIT
        )
    ]


# ==========================================
# 12. MAIN PROGRAM
# ==========================================

def main():

    print("=" * 65)
    print("REFINED DETECTOR - ACTUAL DATA REPLAY")
    print("=" * 65)

    protected_files = [
        FRAME_FILE,
        EVENT_FILE,
        PROFILE_FILE,
        BASELINE_FILE,
        PROJECT / "src"
        / "33_corrected_blink_detector.py",
        PROJECT / "src"
        / "50_refined_blink_detector.py"
    ]

    before_hashes = {
        str(path): file_hash(path)
        for path in protected_files
    }

    config = load_configuration()

    frames = load_frames()

    saved_events = load_jsonl(EVENT_FILE)

    print("Participant:", PARTICIPANT_ID)
    print("Session:", SESSION_ID)
    print("Recorded frames:", len(frames))
    print("Saved events:", len(saved_events))

    print("\n--- ACTIVE CONFIGURATION ---")

    print(
        "Open threshold:",
        config["open_threshold"]
    )

    print(
        "Closed threshold:",
        config["closed_threshold"]
    )

    print(
        "Transition timeout:",
        config["max_transition_seconds"]
    )

    print(
        "Maximum frame gap:",
        config["max_frame_gap_seconds"]
    )

    # Run original detector

    old_result = replay(
        original.BlinkDetector,
        frames,
        config
    )

    # Run refined detector

    new_result = replay(
        refined.BlinkDetector,
        frames,
        config
    )

    old_summary = summarize(
        old_result,
        config
    )

    new_summary = summarize(
        new_result,
        config
    )

    original_reproduced = (
        compare_with_saved_events(
            old_result["events"],
            saved_events
        )
    )

    print("\n--- ORIGINAL LOG VERIFICATION ---")

    print(
        "Original saved events reproduced:",
        original_reproduced
    )

    print("\n--- ORIGINAL DETECTOR ---")

    print(
        json.dumps(
            old_summary,
            indent=4
        )
    )

    print("\n--- REFINED DETECTOR ---")

    print(
        json.dumps(
            new_summary,
            indent=4
        )
    )

    # Compare target closure

    old_target = find_target_events(
        old_result["events"]
    )

    new_target = find_target_events(
        new_result["events"]
    )

    print("\n--- TARGET CLOSURE ANALYSIS ---")

    print(
        "Original target prolonged closures:",
        len(old_target)
    )

    print(
        "Refined target prolonged closures:",
        len(new_target)
    )

    for event in new_target:

        print("\nRecovered target event:")

        print(
            json.dumps(
                event,
                indent=4
            )
        )

    # Original rejection evidence

    target_rejections = [
        rejection
        for rejection in old_result["rejections"]
        if (
            TARGET_START
            <= rejection["timestamp"]
            <= TARGET_END
        )
    ]

    print("\n--- ORIGINAL TARGET REJECTIONS ---")

    print(
        json.dumps(
            target_rejections,
            indent=4
        )
    )

    # Compare full-session results

    print("\n--- COMPARISON ---")

    fields = [
        "complete_events",
        "rejected_events",
        "short_closure_candidates",
        "extended_closures",
        "prolonged_closures",
        "recovered_reopenings"
    ]

    for field in fields:

        print(
            f"{field}: "
            f"{old_summary[field]} -> "
            f"{new_summary[field]}"
        )

    print(
        "Known-state coverage: "
        f"{old_summary['state_coverage']['known_state_coverage_percent']:.4f}%"
        " -> "
        f"{new_summary['state_coverage']['known_state_coverage_percent']:.4f}%"
    )

    print(
        "PERCLOS proxy: "
        f"{old_summary['state_coverage']['perclos_proxy_percent']:.4f}%"
        " -> "
        f"{new_summary['state_coverage']['perclos_proxy_percent']:.4f}%"
    )

    # Verify protected files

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

    # Functional checks

    checks = {
        "original_recording_reproduced":
            original_reproduced,

        "original_event_timing_valid":
            old_summary["event_timing_valid"],

        "refined_event_timing_valid":
            new_summary["event_timing_valid"],

        "original_target_closure_missing":
            len(old_target) == 0,

        "refined_target_closure_recovered":
            len(new_target) == 1,

        "protected_files_unchanged":
            files_unchanged
    }

    print("\n--- FUNCTIONAL CHECKS ---")

    for name, passed in checks.items():

        status = "PASS" if passed else "FAIL"

        print(f"[{status}] {name}")

    passed_count = sum(
        checks.values()
    )

    print(
        f"\nChecks passed: "
        f"{passed_count}/{len(checks)}"
    )

    # Save report

    report = {
        "participant_id": PARTICIPANT_ID,
        "session_id": SESSION_ID,
        "detector_version": "2.0",
        "recorded_frames": len(frames),
        "configuration": config,
        "original_detector": old_summary,
        "refined_detector": new_summary,
        "original_target_events": old_target,
        "refined_target_events": new_target,
        "original_target_rejections": target_rejections,
        "checks": checks,
        "all_checks_passed": all(checks.values()),
        "file_integrity": integrity,
        "baseline_modified": not integrity[
            str(BASELINE_FILE)
        ],
        "baseline_compatibility_verified": False,
        "event_level_ground_truth_available": False,
        "clinical_validation": False,
        "driving_validation": False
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
        / f"refined_detector_replay_{timestamp}.json"
    )

    report_path.write_text(
        json.dumps(report, indent=4),
        encoding="utf-8"
    )

    event_path = (
        RESULTS
        / f"refined_replay_events_{SESSION_ID}_{timestamp}.json"
    )

    event_path.write_text(
        json.dumps(
            new_result["events"],
            indent=4
        ),
        encoding="utf-8"
    )

    print("\n--- FINAL VERIFICATION ---")

    print("Report saved:", report_path)
    print("Refined events saved:", event_path)
    print("Protected files unchanged:", files_unchanged)
    print("Webcam opened: No")
    print("Baseline compatibility verified: No")

    if not all(checks.values()):

        raise RuntimeError(
            "Replay verification failed. "
            "Inspect the report before proceeding."
        )

    print("\nALL REPLAY FUNCTIONAL CHECKS PASSED")


if __name__ == "__main__":

    main()

#python -m py_compile src/51_refined_detector_replay.py
#python src/51_refined_detector_replay.py