
import csv
import json
import math
import hashlib
import importlib

from pathlib import Path
from datetime import datetime
from collections import Counter

ROOT = Path(__file__).resolve().parent.parent

PARTICIPANT = "P002"

PARTICIPANT_DIR = (
    ROOT / "baseline" / "profiles" / PARTICIPANT
)

BASELINE_FILE = (
    PARTICIPANT_DIR / "generated_baselines"
    / "personalized_baseline_v2.json"
)

ACCEPTANCE_FILE = (
    PARTICIPANT_DIR / "quality_reports"
    / "baseline_acceptance_P002_20261214_002452_764324.json"
)

PROFILE_FILE = PARTICIPANT_DIR / "profile.json"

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


def require(condition, message):

    if not condition:
        raise RuntimeError(message)


def read_json(path):

    return json.loads(
        path.read_text(encoding="utf-8-sig")
    )


def read_csv(path):

    with path.open(
        newline="", encoding="utf-8-sig"
    ) as file:

        return list(csv.DictReader(file))


def file_hash(path):

    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest()


baseline = read_json(BASELINE_FILE)
acceptance = read_json(ACCEPTANCE_FILE)
profile = read_json(PROFILE_FILE)

require(
    baseline["participant_id"] == PARTICIPANT
    and acceptance["participant_id"] == PARTICIPANT
    and profile["participant_id"] == PARTICIPANT,
    "Participant identity mismatch."
)

require(
    acceptance["baseline_sessions_accepted"] is True
    and acceptance["all_technical_checks_passed"] is True,
    "Baseline acceptance verification failed."
)

session_ids = acceptance["session_ids"]

require(
    len(session_ids) == 3
    and session_ids == baseline["session_ids"],
    "Accepted session inventory mismatch."
)

original_config = baseline["configuration"]

original_open = float(
    original_config["open_threshold"]
)

original_closed = float(
    original_config["closed_threshold"]
)

duration = float(
    baseline["session_duration_seconds"]
)

minimum_coverage = float(
    profile["minimum_time_coverage_percent"]
)

require(
    duration == 300 and minimum_coverage == 90,
    "Unexpected observation configuration."
)

protected = {}

# Protect all existing participant files.

for path in PARTICIPANT_DIR.rglob("*"):

    if path.is_file():
        protected[path] = file_hash(path)

for filename in [
    "33_corrected_blink_detector.py",
    "50_refined_blink_detector.py",
    "72_participant_baseline_generation.py"
]:

    path = ROOT / "src" / filename
    protected[path] = file_hash(path)


def verify_integrity():

    for path, digest in protected.items():

        require(
            path.is_file()
            and file_hash(path) == digest,
            f"Protected file changed: {path}"
        )


# Verify and load accepted recordings.

recordings = {}

for report in acceptance["session_reports"]:

    session_id = report["session_id"]

    require(
        session_id in session_ids
        and report["passed"] is True,
        "Unaccepted recording encountered."
    )

    folder = (
        PARTICIPANT_DIR / "sessions" / session_id
    )

    for filename, digest in (
        report["source_file_hashes"].items()
    ):

        path = folder / filename

        require(
            path.is_file()
            and file_hash(path) == digest,
            f"Source hash mismatch: {path}"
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
        metadata["participant_id"] == PARTICIPANT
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


# ==================================================
# 1. VERIFY ORIGINAL STORED FEATURE CALCULATIONS
# ==================================================

print("=" * 75)
print("P002 - BASELINE COMPATIBILITY VERIFICATION")
print("=" * 75)

print("Accepted sessions:", len(session_ids))
print("Excluded sessions:", acceptance["excluded_session_ids"])
print("Source integrity: PASS")

stored_features = {
    item["session_id"]: item["features"]
    for item in baseline["session_features"]
}

reference_checks = 0

for session_id in session_ids:

    recording = recordings[session_id]

    result = generator.refined.extract_features(
        recording["events"],
        recording["frames"],
        original_config,
        duration
    )

    for name in FEATURES:

        actual = result["features"][name]
        expected = stored_features[session_id][name]

        require(
            math.isclose(
                actual,
                expected,
                rel_tol=1e-8,
                abs_tol=1e-8
            ),
            f"Stored feature mismatch: "
            f"{session_id}/{name}"
        )

        reference_checks += 1

print(
    "Original stored feature reproduction:",
    f"{reference_checks}/24 PASS"
)


# ==================================================
# 2. REPLAY RAW EAR MEASUREMENTS
# ==================================================

def replay_session(session_id, config):

    recording = recordings[session_id]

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

    for row in recording["frames"]:

        timestamp = float(
            row["timestamp_seconds"]
        )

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

    rejection_percent = (
        100 * rejected / attempts
        if attempts else 0
    )

    result.update({
        "session_id": session_id,
        "complete_events": complete,
        "rejected_events": rejected,
        "rejection_percent": rejection_percent,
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
        )
    })

    result["feature_differences"] = {

        name: (
            result["features"][name]
            - stored_features[session_id][name]
        )

        for name in FEATURES
    }

    return result


# ==================================================
# 3. TEST SIX CONFIGURATIONS
# ==================================================

configurations = [
    ("ORIGINAL", 0.0, 0.0),
    ("CANDIDATE_1", -0.04, 0.04),
    ("CANDIDATE_2", -0.04, 0.03),
    ("CANDIDATE_3", -0.04, 0.02),
    ("CANDIDATE_4", -0.04, 0.01),
    ("CANDIDATE_5", -0.04, 0.0)
]

all_results = []

for name, open_offset, closed_offset in configurations:

    config = dict(original_config)

    config["open_threshold"] = (
        original_open + open_offset
    )

    config["closed_threshold"] = (
        original_closed + closed_offset
    )

    require(
        0 <= config["closed_threshold"]
        < config["open_threshold"],
        "Invalid candidate thresholds."
    )

    print("\n" + "=" * 65)
    print(name)
    print("=" * 65)

    print("Open EAR:", config["open_threshold"])
    print("Closed EAR:", config["closed_threshold"])

    sessions = []

    for number, session_id in enumerate(
        session_ids, start=1
    ):

        result = replay_session(
            session_id, config
        )

        result["session_number"] = number

        sessions.append(result)

        observation = result["observation"]

        print(f"\n--- SESSION {number} ---")

        print(
            "Valid coverage:",
            round(
                observation["time_coverage_percent"],
                4
            )
        )

        print(
            "Known coverage:",
            round(
                observation["known_state_coverage_percent"],
                4
            )
        )

        print(
            "Completed events:",
            result["complete_events"]
        )

        print(
            "Rejected events:",
            result["rejected_events"]
        )

        print(
            "Rejection rate:",
            round(result["rejection_percent"], 2)
        )

        print(
            "Prolonged closures:",
            result["prolonged_closures"]
        )

        print(
            "State differences from original:",
            result["state_mismatches"]
        )

        print(
            "Coverage passed:",
            result["coverage_passed"]
        )

        for feature in FEATURES:

            print(
                f"{feature:25s}: "
                f"{result['features'][feature]:.6f}"
            )

    statistics = generator.original.calculate_baseline(
        sessions
    )

    coverage_passes = sum(
        session["coverage_passed"]
        for session in sessions
    )

    minimum_known = min(
        session["observation"][
            "known_state_coverage_percent"
        ]
        for session in sessions
    )

    total_complete = sum(
        session["complete_events"]
        for session in sessions
    )

    total_rejected = sum(
        session["rejected_events"]
        for session in sessions
    )

    total_long = sum(
        session["prolonged_closures"]
        for session in sessions
    )

    total_attempts = total_complete + total_rejected

    pooled_rejection = (
        100 * total_rejected / total_attempts
        if total_attempts else 0
    )

    all_results.append({
        "name": name,
        "configuration": config,
        "sessions": sessions,
        "statistics": statistics,
        "coverage_passes": coverage_passes,
        "minimum_known_coverage": minimum_known,
        "total_complete_events": total_complete,
        "total_rejected_events": total_rejected,
        "pooled_rejection_percent": pooled_rejection,
        "total_prolonged_closures": total_long
    })


# ==================================================
# 4. VERIFY ORIGINAL REPLAY COMPATIBILITY
# ==================================================

original_result = all_results[0]

original_state_mismatches = sum(
    session["state_mismatches"]
    for session in original_result["sessions"]
)

event_count_checks = 0
feature_replay_checks = 0

for session in original_result["sessions"]:

    session_id = session["session_id"]

    report = recordings[session_id]["report"]

    for key in [
        "complete_events",
        "rejected_events",
        "blink_candidates",
        "extended_closures",
        "prolonged_closures"
    ]:

        if session[key] == report[key]:
            event_count_checks += 1

    for feature in FEATURES:

        actual = session["features"][feature]
        expected = stored_features[session_id][feature]

        if math.isclose(
            actual,
            expected,
            rel_tol=1e-5,
            abs_tol=1e-5
        ):

            feature_replay_checks += 1

replay_verified = (
    original_state_mismatches == 0
    and event_count_checks == 15
    and feature_replay_checks == 24
)


# ==================================================
# 5. COMPARISON TABLE
# ==================================================

print("\n" + "=" * 75)
print("BASELINE CONFIGURATION COMPARISON")
print("=" * 75)

print(
    f"{'CONFIGURATION':15s}"
    f"{'MIN KNOWN%':>12s}"
    f"{'PASS':>8s}"
    f"{'EVENTS':>9s}"
    f"{'REJECT%':>10s}"
    f"{'LONG':>7s}"
)

for result in all_results:

    print(
        f"{result['name']:15s}"
        f"{result['minimum_known_coverage']:12.2f}"
        f"{result['coverage_passes']:6d}/3"
        f"{result['total_complete_events']:9d}"
        f"{result['pooled_rejection_percent']:10.2f}"
        f"{result['total_prolonged_closures']:7d}"
    )


print("\n--- BASELINE FEATURE MEAN COMPARISON ---")

print(
    f"{'PARAMETER':25s}"
    + "".join(
        f"{r['name']:>14s}"
        for r in all_results
    )
)

for feature in FEATURES:

    print(
        f"{feature:25s}"
        + "".join(
            f"{r['statistics'][feature]['mean']:14.6f}"
            for r in all_results
        )
    )


# ==================================================
# 6. SAVE DIAGNOSTIC REPORT ONLY
# ==================================================

verify_integrity()

report = {
    "participant_id": PARTICIPANT,
    "created_at": datetime.now().isoformat(),
    "accepted_session_ids": session_ids,
    "excluded_session_ids":
        acceptance["excluded_session_ids"],
    "configurations_tested": len(all_results),
    "replay_evaluations": len(all_results) * len(session_ids),
    "original_stored_feature_checks": reference_checks,
    "original_replay_state_mismatches":
        original_state_mismatches,
    "original_replay_event_checks": event_count_checks,
    "original_replay_feature_checks": feature_replay_checks,
    "original_replay_verified": replay_verified,
    "results": all_results,
    "protected_files_verified": len(protected),
    "protected_files_unchanged": True,
    "new_thresholds_activated": False,
    "new_baseline_generated": False,
    "profile_modified": False,
    "clinical_validation": False,
    "ground_truth_available": False
}

output_dir = (
    ROOT / "results" / "Threshold_Compatibility"
    / PARTICIPANT
)

output_dir.mkdir(
    parents=True, exist_ok=True
)

stamp = datetime.now().strftime(
    "%Y%m%d_%H%M%S_%f"
)

output_file = (
    output_dir
    / f"baseline_compatibility_{stamp}.json"
)

with output_file.open(
    "x", encoding="utf-8"
) as file:

    json.dump(
        report,
        file,
        indent=2,
        allow_nan=False
    )

verify_integrity()

print("\n" + "=" * 65)
print("FINAL VERIFICATION SUMMARY")
print("=" * 65)

print("Configurations tested:", len(all_results))
print("Baseline replay evaluations:", len(all_results) * 3)

print(
    "Stored feature reproduction:",
    f"{reference_checks}/24"
)

print(
    "Original replay state mismatches:",
    original_state_mismatches
)

print(
    "Original replay event count checks:",
    f"{event_count_checks}/15"
)

print(
    "Original replay feature checks:",
    f"{feature_replay_checks}/24"
)

print("Original replay verified:", replay_verified)

print(
    "Protected files verified:",
    len(protected)
)

print("Protected files unchanged: True")
print("Webcam opened: NO")
print("Calibration modified: NO")
print("Baseline modified: NO")
print("Profile modified: NO")
print("New thresholds activated: NO")

print("\nReport:", output_file)

if replay_verified:

    print("\nBASELINE COMPATIBILITY EVALUATION COMPLETED")

else:

    print("\nREPLAY DIFFERENCES REQUIRE REVIEW")
    print("Do not activate candidate thresholds.")
