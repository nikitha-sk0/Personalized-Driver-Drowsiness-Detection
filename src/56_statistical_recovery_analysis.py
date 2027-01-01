
import json
import csv
import math
import hashlib
from pathlib import Path
from datetime import datetime


# ==========================================================
# 1. PROJECT CONFIGURATION
# ==========================================================

PROJECT = Path(__file__).resolve().parents[1]

LOGS = PROJECT / "logs" / "Final_V2"
RESULTS = PROJECT / "results" / "Final_V2"

SESSION_ID = "20261210_164159_827027"
PARTICIPANT_ID = "P001"

EVENT_FILE = LOGS / (
    f"live_monitoring_events_{SESSION_ID}.jsonl"
)

STATISTICS_FILE = RESULTS / (
    f"live_monitoring_statistics_{SESSION_ID}.jsonl"
)

DECISION_FILE = LOGS / (
    f"live_monitoring_decisions_{SESSION_ID}.jsonl"
)

BASELINE_FILE = (
    PROJECT
    / "baseline"
    / "profiles"
    / PARTICIPANT_ID
    / "personalized_baseline_v2.json"
)

PROFILE_FILE = BASELINE_FILE.parent / "profile.json"

CANDIDATE_WINDOWS = [15, 30, 60, 300]

PROLONGED_CLOSURE_THRESHOLD = 1.0
UPDATE_INTERVAL = 5.0

PROTECTED_FILES = [
    EVENT_FILE,
    STATISTICS_FILE,
    DECISION_FILE,
    BASELINE_FILE,
    PROFILE_FILE,
]


# ==========================================================
# 2. FILE UTILITIES
# ==========================================================

def calculate_hash(path):

    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest()


def load_jsonl(path):

    records = []

    with path.open("r", encoding="utf-8") as file:

        for line_number, line in enumerate(file, start=1):

            if not line.strip():
                continue

            try:
                records.append(json.loads(line))

            except json.JSONDecodeError as error:

                raise ValueError(
                    f"Invalid JSON in {path.name}, "
                    f"line {line_number}"
                ) from error

    if not records:

        raise ValueError(
            f"No records found in {path.name}"
        )

    return records


def save_json(path, data):

    with path.open("w", encoding="utf-8") as file:

        json.dump(
            data,
            file,
            indent=4,
            allow_nan=False
        )


# ==========================================================
# 3. INPUT VERIFICATION
# ==========================================================

def verify_inputs():

    print("\nINPUT FILE VERIFICATION")
    print("-" * 65)

    for path in PROTECTED_FILES:

        if not path.is_file():

            raise FileNotFoundError(
                f"Required file missing: {path}"
            )

        print(f"[PASS] {path.name}")

    return {
        str(path): calculate_hash(path)
        for path in PROTECTED_FILES
    }


# ==========================================================
# 4. EVENT VALIDATION
# ==========================================================

def validate_events(events):

    previous_end = -1.0

    for index, event in enumerate(events, start=1):

        start = float(event["start_time"])
        closed_start = float(event["closed_start"])
        reopening = float(event["reopening_start"])
        end = float(event["end_time"])

        closed_duration = float(
            event["closed_eye_time"]
        )

        values = [
            start,
            closed_start,
            reopening,
            end,
            closed_duration
        ]

        if not all(math.isfinite(v) for v in values):

            raise ValueError(
                f"Non-finite timing in event {index}"
            )

        if not (
            0 <= start
            <= closed_start
            <= reopening
            <= end
        ):

            raise ValueError(
                f"Invalid timing order in event {index}"
            )

        if start < previous_end - 0.00001:

            raise ValueError(
                f"Overlapping events at event {index}"
            )

        if not math.isclose(
            reopening - closed_start,
            closed_duration,
            abs_tol=0.00001
        ):

            raise ValueError(
                f"Invalid closed duration in event {index}"
            )

        previous_end = end

    print(
        f"[PASS] {len(events)} event timings verified"
    )


# ==========================================================
# 5. IDENTIFY PROLONGED CLOSURES
# ==========================================================

def identify_prolonged_closures(events):

    prolonged_events = []

    for index, event in enumerate(events, start=1):

        closed_duration = float(
            event["closed_eye_time"]
        )

        if closed_duration >= PROLONGED_CLOSURE_THRESHOLD:

            prolonged_events.append({
                "event_id": event.get("event_id", index),
                "start_time": float(event["start_time"]),
                "closed_start": float(event["closed_start"]),
                "reopening_start": float(
                    event["reopening_start"]
                ),
                "end_time": float(event["end_time"]),
                "closed_eye_time": closed_duration
            })

    return prolonged_events


# ==========================================================
# 6. RECENT EVIDENCE CALCULATION
# ==========================================================

def calculate_recent_evidence(
    prolonged_events,
    current_time,
    window_seconds
):

    window_start = max(
        0.0,
        current_time - window_seconds
    )

    # Only completed events are available to this analysis.
    # No future event information is used.

    recent_events = [

        event for event in prolonged_events

        if window_start < event["end_time"]
        <= current_time
    ]

    latest_event_age = None

    if recent_events:

        latest_end = max(
            event["end_time"]
            for event in recent_events
        )

        latest_event_age = (
            current_time - latest_end
        )

    return {
        "window_seconds": window_seconds,
        "window_start": window_start,
        "window_end": current_time,
        "recent_prolonged_closure_count": len(
            recent_events
        ),
        "recent_event_ids": [
            event["event_id"]
            for event in recent_events
        ],
        "latest_event_age_seconds": latest_event_age,
        "recent_closure_evidence": bool(recent_events)
    }


# ==========================================================
# 7. ANALYZE ACTUAL STATISTICAL UPDATES
# ==========================================================

def analyze_statistical_updates(
    statistics,
    prolonged_events
):

    analysis = []

    previous_timestamp = -1.0

    for record in statistics:

        timestamp = float(
            record["timestamp_seconds"]
        )

        if not math.isfinite(timestamp):

            raise ValueError(
                "Invalid statistical timestamp"
            )

        if timestamp <= previous_timestamp:

            raise ValueError(
                "Statistical timestamps are not increasing"
            )

        previous_timestamp = timestamp

        window_result = record["window_result"]
        comparison = record["comparison"]
        decision = record["statistical_decision"]

        features = window_result["features"]

        if len(features) != 8:

            raise ValueError(
                "Expected eight eye parameters"
            )

        observation = window_result["observation"]

        historical_count = int(
            features["long_closure_count"]
        )

        # Reproduce the existing full-event containment rule.

        historical_events = [

            event for event in prolonged_events

            if event["start_time"] >= timestamp - 300.0

            and event["end_time"] <= timestamp
        ]

        historical_count_verified = (
            historical_count == len(historical_events)
        )

        recent_windows = {}

        for window in CANDIDATE_WINDOWS:

            recent_windows[str(window)] = (
                calculate_recent_evidence(
                    prolonged_events,
                    timestamp,
                    window
                )
            )

        analysis.append({

            "timestamp_seconds": timestamp,

            "comparison_status": comparison[
                "comparison_status"
            ],

            "statistical_status": decision["status"],

            "historical_long_closure_count":
                historical_count,

            "historical_count_verified":
                historical_count_verified,

            "blink_rate": features["blink_rate"],

            "perclos": features["perclos"],

            "valid_time_coverage_percent":
                observation["time_coverage_percent"],

            "known_state_coverage_percent":
                observation[
                    "known_state_coverage_percent"
                ],

            "persistence_counter": decision.get(
                "consecutive_high_updates", 0
            ),

            "recent_windows": recent_windows

        })

    return analysis


# ==========================================================
# 8. PROJECTED EVIDENCE EXPIRATION
# ==========================================================

def analyze_evidence_expiration(prolonged_events):

    expiration_results = []

    for event in prolonged_events:

        event_result = {

            "event_id": event["event_id"],

            "event_end_time": event["end_time"],

            "closed_eye_time": event["closed_eye_time"],

            "candidate_expirations": {}

        }

        for window in CANDIDATE_WINDOWS:

            expiration_results_time = (
                event["end_time"] + window
            )

            event_result["candidate_expirations"][
                str(window)
            ] = {

                "window_seconds": window,

                "completion_based_expiration_seconds":
                    expiration_results_time,

                "full_event_containment_expiration_seconds":
                    event["start_time"] + window

            }

        expiration_results.append(event_result)

    return expiration_results


# ==========================================================
# 9. COUNTERFACTUAL FRESHNESS GATE
# ==========================================================

def evaluate_freshness_gate(analysis):

    results = {}

    for window in CANDIDATE_WINDOWS:

        original_alerts = 0
        retained_alerts = 0
        suppressed_alerts = 0

        for record in analysis:

            original_alert = (
                record["statistical_status"] == "ALERT"
            )

            if not original_alert:
                continue

            original_alerts += 1

            recent_evidence = record[
                "recent_windows"
            ][str(window)]["recent_closure_evidence"]

            if recent_evidence:

                retained_alerts += 1

            else:

                suppressed_alerts += 1

        results[str(window)] = {

            "window_seconds": window,

            "original_statistical_alert_updates":
                original_alerts,

            "retained_alert_updates":
                retained_alerts,

            "suppressed_alert_updates":
                suppressed_alerts

        }

    return results


# ==========================================================
# 10. SYNTHETIC BOUNDARY TESTS
# ==========================================================

def run_boundary_tests():

    synthetic_events = [

        {
            "event_id": 1,
            "start_time": 95.0,
            "closed_start": 95.1,
            "reopening_start": 99.9,
            "end_time": 100.0,
            "closed_eye_time": 4.8
        }

    ]

    tests = [

        ("Future event excluded", 99.0, 15, 0),

        ("Completed event included", 100.0, 15, 1),

        ("Recent event retained", 114.9, 15, 1),

        ("15-second expiration", 115.0, 15, 0),

        ("30-second retention", 115.0, 30, 1),

        ("30-second expiration", 130.0, 30, 0),

        ("60-second expiration", 160.0, 60, 0),

        ("300-second expiration", 400.0, 300, 0),

    ]

    results = []

    print("\nSYNTHETIC BOUNDARY TESTS")
    print("-" * 65)

    for name, timestamp, window, expected in tests:

        actual = calculate_recent_evidence(
            synthetic_events,
            timestamp,
            window
        )["recent_prolonged_closure_count"]

        passed = actual == expected

        results.append({

            "test": name,
            "expected": expected,
            "actual": actual,
            "passed": passed

        })

        status = "PASS" if passed else "FAIL"

        print(f"[{status}] {name}")

    if not all(test["passed"] for test in results):

        raise AssertionError(
            "Recent evidence boundary test failed"
        )

    return results


# ==========================================================
# 11. DISPLAY ANALYSIS
# ==========================================================

def display_analysis(analysis):

    print("\nACTUAL STATISTICAL UPDATE ANALYSIS")
    print("-" * 90)

    print(
        f"{'Time':>8}"
        f"{'Historical':>12}"
        f"{'15s':>7}"
        f"{'30s':>7}"
        f"{'60s':>7}"
        f"{'300s':>7}"
        f"{'Counter':>10}"
        f"{'Decision':>14}"
    )

    print("-" * 90)

    for record in analysis:

        windows = record["recent_windows"]

        counts = [

            windows[str(window)][
                "recent_prolonged_closure_count"
            ]

            for window in CANDIDATE_WINDOWS

        ]

        print(
            f"{record['timestamp_seconds']:>8.2f}"
            f"{record['historical_long_closure_count']:>12}"
            f"{counts[0]:>7}"
            f"{counts[1]:>7}"
            f"{counts[2]:>7}"
            f"{counts[3]:>7}"
            f"{record['persistence_counter']:>10}"
            f"{record['statistical_status']:>14}"
        )


def display_expirations(expirations):

    print("\nPROJECTED EVIDENCE EXPIRATION")
    print("-" * 65)

    for event in expirations:

        print(f"\nEvent ID: {event['event_id']}")

        print(
            f"Event completed: "
            f"{event['event_end_time']:.4f} s"
        )

        for window in CANDIDATE_WINDOWS:

            result = event[
                "candidate_expirations"
            ][str(window)]

            expiration = result[
                "completion_based_expiration_seconds"
            ]

            print(
                f"{window:>3}-second window: "
                f"{expiration:.4f} s"
            )


def display_freshness_results(results):

    print("\nFRESHNESS GATE ANALYSIS")
    print("-" * 65)

    print(
        f"{'Window':>10}"
        f"{'Original':>12}"
        f"{'Retained':>12}"
        f"{'Suppressed':>14}"
    )

    for window in CANDIDATE_WINDOWS:

        result = results[str(window)]

        print(
            f"{window:>9}s"
            f"{result['original_statistical_alert_updates']:>12}"
            f"{result['retained_alert_updates']:>12}"
            f"{result['suppressed_alert_updates']:>14}"
        )


# ==========================================================
# 12. CSV REPORT GENERATION
# ==========================================================

def save_csv_report(path, analysis):

    fieldnames = [

        "timestamp_seconds",
        "statistical_status",
        "historical_long_closure_count",
        "historical_count_verified",
        "blink_rate",
        "perclos",
        "persistence_counter",
        "valid_time_coverage_percent",
        "known_state_coverage_percent",
        "recent_15s_count",
        "recent_30s_count",
        "recent_60s_count",
        "recent_300s_count"

    ]

    with path.open(
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames
        )

        writer.writeheader()

        for record in analysis:

            row = {

                key: record[key]

                for key in fieldnames

                if key in record

            }

            for window in CANDIDATE_WINDOWS:

                row[f"recent_{window}s_count"] = (

                    record["recent_windows"][
                        str(window)
                    ][
                        "recent_prolonged_closure_count"
                    ]

                )

            writer.writerow(row)


# ==========================================================
# 13. MAIN PROGRAM
# ==========================================================

def main():

    print("=" * 75)

    print(
        "STAGE 18.7.2 - STATISTICAL RECOVERY ANALYSIS"
    )

    print("=" * 75)

    print(f"Participant: {PARTICIPANT_ID}")
    print(f"Session: {SESSION_ID}")

    print("Mode: OFFLINE ANALYSIS")

    original_hashes = verify_inputs()

    events = load_jsonl(EVENT_FILE)

    statistics = load_jsonl(STATISTICS_FILE)

    decisions = load_jsonl(DECISION_FILE)

    with BASELINE_FILE.open(
        "r",
        encoding="utf-8"
    ) as file:

        baseline = json.load(file)

    if baseline["participant_id"] != PARTICIPANT_ID:

        raise ValueError(
            "Baseline participant mismatch"
        )

    if str(baseline["baseline_version"]) != "2.0":

        raise ValueError(
            "Expected personalized baseline V2"
        )

    print("\nRECORDING INFORMATION")
    print("-" * 65)

    print(f"Completed events: {len(events)}")

    print(
        f"Statistical updates: {len(statistics)}"
    )

    print(
        f"Decision transitions: {len(decisions)}"
    )

    print("[PASS] Personalized baseline V2 verified")

    validate_events(events)

    prolonged_events = (
        identify_prolonged_closures(events)
    )

    print("\nPROLONGED CLOSURE EVENTS")
    print("-" * 65)

    print(
        f"Total prolonged closures: "
        f"{len(prolonged_events)}"
    )

    for event in prolonged_events:

        print(
            f"Event {event['event_id']}: "
            f"closed for "
            f"{event['closed_eye_time']:.4f} seconds"
        )

    boundary_tests = run_boundary_tests()

    analysis = analyze_statistical_updates(
        statistics,
        prolonged_events
    )

    display_analysis(analysis)

    historical_count_checks = sum(

        record["historical_count_verified"]

        for record in analysis

    )

    if historical_count_checks != len(analysis):

        raise AssertionError(
            "Historical closure count mismatch"
        )

    print(
        f"\n[PASS] Historical count verification: "
        f"{historical_count_checks}/{len(analysis)}"
    )

    expirations = analyze_evidence_expiration(
        prolonged_events
    )

    display_expirations(expirations)

    freshness_results = evaluate_freshness_gate(
        analysis
    )

    display_freshness_results(freshness_results)

    minimum_valid_coverage = min(

        record["valid_time_coverage_percent"]

        for record in analysis

    )

    minimum_known_coverage = min(

        record["known_state_coverage_percent"]

        for record in analysis

    )

    file_integrity = {

        path: calculate_hash(Path(path)) == old_hash

        for path, old_hash in original_hashes.items()

    }

    protected_files_unchanged = all(
        file_integrity.values()
    )

    if not protected_files_unchanged:

        raise RuntimeError(
            "Protected input file was modified"
        )

    timestamp = datetime.now().strftime(
        "%Y%m%d_%H%M%S_%f"
    )

    RESULTS.mkdir(
        parents=True,
        exist_ok=True
    )

    report_file = RESULTS / (

        f"statistical_recovery_analysis_"
        f"{timestamp}.json"

    )

    csv_file = RESULTS / (

        f"statistical_recovery_analysis_"
        f"{timestamp}.csv"

    )

    report = {

        "participant_id": PARTICIPANT_ID,

        "session_id": SESSION_ID,

        "analysis_type":
            "OFFLINE_STATISTICAL_RECOVERY_ANALYSIS",

        "baseline_version": "2.0",

        "completed_events": len(events),

        "prolonged_closures": prolonged_events,

        "statistical_update_count": len(statistics),

        "candidate_windows": CANDIDATE_WINDOWS,

        "boundary_tests": boundary_tests,

        "historical_count_checks_passed":
            historical_count_checks,

        "minimum_valid_time_coverage_percent":
            minimum_valid_coverage,

        "minimum_known_state_coverage_percent":
            minimum_known_coverage,

        "statistical_update_analysis": analysis,

        "projected_expirations": expirations,

        "freshness_gate_analysis": freshness_results,

        "protected_files_unchanged":
            protected_files_unchanged,

        "file_integrity": file_integrity,

        "selected_recent_window": None,

        "decision_engine_modified": False,

        "baseline_modified": False,

        "clinical_validation": False,

        "driving_validation": False,

        "limitations": [

            "Candidate windows are experimental.",

            "Recent evidence uses completed event times.",

            "Freshness gating is not a full decision replay.",

            "Immediate closure alerts are not modified.",

            "Projected expiration is not observed recovery.",

            "Short-window measurement quality is not "
            "independently evaluated.",

            "One controlled session cannot establish "
            "drowsiness detection accuracy."

        ]

    }

    save_json(report_file, report)

    save_csv_report(csv_file, analysis)

    print("\nFINAL VERIFICATION")
    print("-" * 65)

    print(
        f"Boundary tests passed: "
        f"{sum(t['passed'] for t in boundary_tests)}"
        f"/{len(boundary_tests)}"
    )

    print(
        f"Historical count checks: "
        f"{historical_count_checks}/{len(analysis)}"
    )

    print(
        f"Minimum valid coverage: "
        f"{minimum_valid_coverage:.4f}%"
    )

    print(
        f"Minimum known-state coverage: "
        f"{minimum_known_coverage:.4f}%"
    )

    print(
        f"Protected files unchanged: "
        f"{protected_files_unchanged}"
    )

    print("Decision engine modified: False")
    print("Baseline modified: False")
    print("Recent window selected: None")

    print("\nREPORTS SAVED")

    print(report_file)
    print(csv_file)

    print("\n" + "=" * 75)

    print("STATISTICAL RECOVERY ANALYSIS COMPLETED")

    print("=" * 75)


if __name__ == "__main__":

    main()

#python src/56_statistical_recovery_analysis.py