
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

RESULTS = ROOT / "results" / "Generalized_Optimization"

manager = importlib.import_module(
    "89_generalized_baseline_manager"
)

detector_module = importlib.import_module(
    "50_refined_blink_detector"
)

WINDOW_SECONDS = 300
UPDATE_SECONDS = 5
MINIMUM_COVERAGE = 90.0
MINIMUM_THRESHOLD_GAP = 0.03

OPEN_OFFSETS = [0.0, -0.01, -0.02, -0.03, -0.04]
CLOSED_OFFSETS = [0.0, 0.01, 0.02, 0.03, 0.04]


def require(condition, message):

    if not condition:
        raise RuntimeError(message)


def file_hash(path):

    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest()


def load_frames(path):

    require(
        path.is_file(),
        f"Recording not found: {path}"
    )

    with path.open(
        newline="", encoding="utf-8-sig"
    ) as file:

        rows = list(csv.DictReader(file))

    require(
        len(rows) >= 2,
        "Insufficient recorded frames."
    )

    required_columns = {
        "timestamp_seconds",
        "valid_measurement",
        "face_count",
        "average_ear"
    }

    require(
        required_columns.issubset(rows[0]),
        "Required recording columns are missing."
    )

    frames = []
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

        require(
            previous_timestamp is None
            or timestamp > previous_timestamp,
            "Frame timestamps are not increasing."
        )

        valid = (
            row["valid_measurement"] == "1"
            and row["face_count"] == "1"
            and row.get("duplicate_image", "0") != "1"
            and bool(row["average_ear"])
        )

        ear = None

        if valid:

            try:
                ear = float(row["average_ear"])

                valid = (
                    math.isfinite(ear)
                    and ear >= 0
                )

            except (ValueError, TypeError):
                valid = False

        if not valid:
            ear = None

        frames.append(
            (timestamp, valid, ear)
        )

        previous_timestamp = timestamp

    return frames


def replay(frames, config):

    detector = detector_module.BlinkDetector(
        open_threshold=config["open_threshold"],
        closed_threshold=config["closed_threshold"],
        max_frame_gap=config["max_frame_gap_seconds"],
        max_transition_time=config[
            "max_transition_seconds"
        ]
    )

    events = []
    intervals = []
    state_counts = Counter()

    previous = None

    valid_time = 0.0
    known_time = 0.0

    max_gap = config["max_frame_gap_seconds"]

    known_states = {
        "OPEN",
        "CLOSING",
        "CLOSED",
        "REOPENING"
    }

    for timestamp, valid, ear in frames:

        event = detector.update(
            ear, timestamp
        )

        state = detector.state

        state_counts[state] += 1

        if event is not None:
            events.append(event)

        if previous is not None:

            prev_time, prev_valid, prev_state = previous

            gap = timestamp - prev_time

            if (
                valid
                and prev_valid
                and 0 < gap <= max_gap
            ):

                known = prev_state in known_states

                valid_time += gap

                if known:
                    known_time += gap

                intervals.append(
                    (prev_time, timestamp, known)
                )

        previous = (
            timestamp,
            valid,
            state
        )

    detector.reset()

    duration = (
        frames[-1][0] - frames[0][0]
    )

    require(
        duration >= WINDOW_SECONDS,
        "Recording must cover at least 300 seconds."
    )

    window_results = []

    end = frames[0][0] + WINDOW_SECONDS

    while end <= frames[-1][0]:

        start = end - WINDOW_SECONDS

        window_valid = 0.0
        window_known = 0.0

        for left, right, known in intervals:

            overlap = max(
                0.0,
                min(right, end)
                - max(left, start)
            )

            window_valid += overlap

            if known:
                window_known += overlap

        valid_percent = (
            100 * window_valid / WINDOW_SECONDS
        )

        known_percent = (
            100 * window_known / WINDOW_SECONDS
        )

        window_results.append({
            "window_end": end,
            "valid_coverage": valid_percent,
            "known_coverage": known_percent,
            "passed": (
                valid_percent >= MINIMUM_COVERAGE
                and known_percent >= MINIMUM_COVERAGE
            )
        })

        end += UPDATE_SECONDS

    require(
        bool(window_results),
        "No complete observation windows."
    )

    attempts = (
        len(events) + detector.rejected_count
    )

    prolonged = [
        event for event in events
        if event["closed_eye_time"] >= 1.0
    ]

    return {
        "configuration": dict(config),
        "recording_duration_seconds": duration,
        "valid_coverage": 100 * valid_time / duration,
        "known_coverage": 100 * known_time / duration,
        "minimum_window_valid_coverage": min(
            w["valid_coverage"]
            for w in window_results
        ),
        "minimum_window_known_coverage": min(
            w["known_coverage"]
            for w in window_results
        ),
        "total_windows": len(window_results),
        "windows_passed": sum(
            w["passed"] for w in window_results
        ),
        "all_windows_passed": all(
            w["passed"] for w in window_results
        ),
        "complete_events": len(events),
        "rejected_events": detector.rejected_count,
        "rejection_percent": (
            100 * detector.rejected_count / attempts
            if attempts else 0.0
        ),
        "unknown_frames": state_counts["UNKNOWN"],
        "prolonged_closures": len(prolonged),
        "rejection_reasons": dict(
            detector.rejection_reasons
        ),
        "window_results": window_results
    }


def optimize(frames, original_config):

    original_open = float(
        original_config["open_threshold"]
    )

    original_closed = float(
        original_config["closed_threshold"]
    )

    require(
        math.isfinite(original_open)
        and math.isfinite(original_closed)
        and 0 <= original_closed < original_open,
        "Invalid original thresholds."
    )

    reference = replay(
        frames, original_config
    )

    reference["name"] = "ORIGINAL"
    reference["open_offset"] = 0.0
    reference["closed_offset"] = 0.0

    results = [reference]

    if reference["all_windows_passed"]:

        return {
            "status": "ORIGINAL_CONFIGURATION_PASSES",
            "selected_candidate": reference,
            "results": results
        }

    if (
        reference["minimum_window_valid_coverage"]
        < MINIMUM_COVERAGE
    ):

        return {
            "status": "RECORDING_QUALITY_REVIEW_REQUIRED",
            "selected_candidate": None,
            "results": results
        }

    for open_offset in OPEN_OFFSETS:

        for closed_offset in CLOSED_OFFSETS:

            if (
                open_offset == 0
                and closed_offset == 0
            ):
                continue

            open_t = original_open + open_offset
            closed_t = original_closed + closed_offset

            if not (
                0 <= closed_t < open_t
                and open_t - closed_t
                >= MINIMUM_THRESHOLD_GAP - 1e-12
            ):
                continue

            config = dict(original_config)

            config["open_threshold"] = open_t
            config["closed_threshold"] = closed_t

            result = replay(frames, config)

            result["name"] = (
                f"CANDIDATE_{len(results):02d}"
            )

            result["open_offset"] = open_offset
            result["closed_offset"] = closed_offset

            results.append(result)

    passing = [
        result for result in results
        if result["all_windows_passed"]
    ]

    if not passing:

        return {
            "status": "NO_COMPATIBLE_CANDIDATE",
            "selected_candidate": None,
            "results": results
        }

    # Preserve the closed-eye threshold where possible.
    # Prefer smaller changes among passing candidates.

    passing.sort(
        key=lambda result: (
            abs(result["closed_offset"]),
            abs(result["open_offset"]),
            -result["minimum_window_known_coverage"],
            result["rejection_percent"]
        )
    )

    return {
        "status": "CANDIDATE_REQUIRES_VERIFICATION",
        "selected_candidate": passing[0],
        "results": results
    }


def resolve_recording(participant_id, session_id, source):

    require(
        session_id
        and all(
            char.isdigit() or char == "_"
            for char in session_id
        ),
        "Invalid session ID."
    )

    log_directory = (
        ROOT / "logs" / source / participant_id
    )

    result_directory = (
        ROOT / "results" / source / participant_id
    )

    frame_path = (
        log_directory
        / f"live_monitoring_frames_{session_id}.csv"
    )

    summary_path = (
        result_directory
        / f"live_monitoring_summary_{session_id}.json"
    )

    require(
        summary_path.is_file(),
        "Recording summary not found."
    )

    summary = json.loads(
        summary_path.read_text(
            encoding="utf-8-sig"
        )
    )

    require(
        summary["participant_id"] == participant_id
        and summary["session_id"] == session_id,
        "Recording identity mismatch."
    )

    return frame_path, summary_path


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--participant", required=True
    )

    parser.add_argument(
        "--session", required=True
    )

    parser.add_argument(
        "--source",
        choices=[
            "MultiParticipant_V3",
            "Common_Monitoring_V3"
        ],
        default="MultiParticipant_V3"
    )

    args = parser.parse_args()

    participant_id = (
        args.participant.strip().upper()
    )

    print("=" * 70)
    print("GENERALIZED THRESHOLD OPTIMIZATION")
    print("=" * 70)

    protected = manager.protected_snapshot()

    data = manager.load_baseline(
        participant_id,
        selection="active"
    )

    require(
        data["participant_id"] == participant_id,
        "Baseline participant mismatch."
    )

    require(
        float(data["reference_duration_seconds"])
        == WINDOW_SECONDS,
        "Unsupported baseline duration."
    )

    frame_path, summary_path = resolve_recording(
        participant_id,
        args.session,
        args.source
    )

    protected[frame_path] = file_hash(frame_path)
    protected[summary_path] = file_hash(summary_path)

    baseline_path = Path(data["baseline_path"])

    protected[baseline_path] = file_hash(
        baseline_path
    )

    try:

        frames = load_frames(frame_path)

        config = data["configuration"]

        print("Participant:", participant_id)
        print("Session:", args.session)
        print("Baseline version:", data["baseline_version"])
        print("Total frames:", len(frames))
        print("Original open EAR:", config["open_threshold"])
        print("Original closed EAR:", config["closed_threshold"])

        outcome = optimize(frames, config)

        print("\n--- CONFIGURATION COMPARISON ---")

        print(
            f"{'OPEN':>8} {'CLOSED':>8} "
            f"{'MIN KNOWN%':>12} "
            f"{'PASS':>8} {'EVENTS':>8} "
            f"{'REJECT%':>9}"
        )

        for result in outcome["results"]:

            candidate = result["configuration"]

            passed = (
                f"{result['windows_passed']}/"
                f"{result['total_windows']}"
            )

            print(
                f"{candidate['open_threshold']:8.4f} "
                f"{candidate['closed_threshold']:8.4f} "
                f"{result['minimum_window_known_coverage']:12.2f} "
                f"{passed:>8} "
                f"{result['complete_events']:8d} "
                f"{result['rejection_percent']:9.2f}"
            )

        print("\nStatus:", outcome["status"])

        selected = outcome["selected_candidate"]

        if selected is not None:

            print("\n--- SELECTED CONFIGURATION ---")

            print(
                "Open threshold:",
                selected["configuration"]["open_threshold"]
            )

            print(
                "Closed threshold:",
                selected["configuration"]["closed_threshold"]
            )

            print(
                "Minimum known coverage:",
                round(
                    selected["minimum_window_known_coverage"],
                    4
                )
            )

            print(
                "Closed threshold preserved:",
                selected["closed_offset"] == 0
            )

    finally:

        manager.verify_protected(protected)

    report = {
        "participant_id": participant_id,
        "created_at": datetime.now().isoformat(),
        "session_id": args.session,
        "recording_source": args.source,
        "frame_file": str(frame_path),
        "frame_sha256": file_hash(frame_path),
        "recording_summary": str(summary_path),
        "recording_summary_sha256": file_hash(summary_path),
        "baseline_file": str(baseline_path),
        "baseline_sha256": data["baseline_sha256"],
        "original_configuration": data["configuration"],
        "minimum_coverage_percent": MINIMUM_COVERAGE,
        "window_seconds": WINDOW_SECONDS,
        "update_seconds": UPDATE_SECONDS,
        "configurations_tested": len(outcome["results"]),
        **outcome,
        "protected_files_unchanged": True,
        "thresholds_activated": False,
        "baseline_modified": False,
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
        / f"threshold_optimization_{stamp}.json"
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

    print("\n--- FINAL SUMMARY ---")
    print("Configurations tested:", len(outcome["results"]))
    print("Protected files verified:", len(protected))
    print("Protected files unchanged: YES")
    print("Webcam opened: NO")
    print("Baseline modified: NO")
    print("Profile modified: NO")
    print("New thresholds activated: NO")
    print("Report:", output_path)

    print("\nGENERALIZED OPTIMIZATION COMPLETED")


if __name__ == "__main__":
    main()
