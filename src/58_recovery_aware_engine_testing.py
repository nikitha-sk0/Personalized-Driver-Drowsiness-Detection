
import importlib
import json
import hashlib

from pathlib import Path
from datetime import datetime


# ==========================================================
# 1. CONFIGURATION
# ==========================================================

PROJECT = Path(__file__).resolve().parents[1]

RESULTS = PROJECT / "results" / "Final_V2"

PARTICIPANT_ID = "P001"

v3 = importlib.import_module(
    "57_recovery_aware_decision_engine"
)

v2 = importlib.import_module(
    "44_refined_decision_engine"
)

deviation = importlib.import_module(
    "39_deviation_engine"
)

loader = importlib.import_module(
    "54_refined_baseline_loading"
)

BASELINE_FILE = (
    PROJECT
    / "baseline"
    / "profiles"
    / PARTICIPANT_ID
    / "personalized_baseline_v2.json"
)

PROFILE_FILE = BASELINE_FILE.parent / "profile.json"

PROTECTED_FILES = [

    BASELINE_FILE,

    PROFILE_FILE,

    PROJECT / "src" / "42_decision_engine.py",

    PROJECT / "src" / "44_refined_decision_engine.py",

    PROJECT / "src" / "57_recovery_aware_decision_engine.py"

]

TEST_RESULTS = []


# ==========================================================
# 2. FILE INTEGRITY
# ==========================================================

def calculate_hash(path):

    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest()


def capture_hashes():

    return {

        str(path): calculate_hash(path)

        for path in PROTECTED_FILES

    }


# ==========================================================
# 3. TEST RESULT RECORDING
# ==========================================================

def check(name, actual, expected):

    passed = actual == expected

    TEST_RESULTS.append({

        "test": name,

        "expected": expected,

        "actual": actual,

        "passed": passed

    })

    status = "PASS" if passed else "FAIL"

    print(f"[{status}] {name}")

    if not passed:

        print(f"       Expected: {expected}")

        print(f"       Actual:   {actual}")

    return passed


# ==========================================================
# 4. LOAD VERIFIED BASELINE
# ==========================================================

def load_baseline():

    baseline = loader.load_personalized_baseline(

        participant_id=PARTICIPANT_ID,

        verbose=False

    )

    if str(
        baseline["baseline"]["baseline_version"]
    ) != "2.0":

        raise ValueError(
            "Expected personalized baseline V2"
        )

    return baseline


# ==========================================================
# 5. GENERATE SYNTHETIC FEATURE COMPARISONS
# ==========================================================

def create_comparison(
    baseline,
    scenario="normal"
):

    statistics = baseline["statistics"]

    features = {

        name: data["mean"]

        for name, data in statistics.items()

    }

    if scenario == "correlated":

        features["blink_rate"] = 30.0

        features["perclos"] = 6.0

    elif scenario == "closure":

        features["blink_rate"] = 30.0

        features["perclos"] = 6.0

        features["long_closure_count"] = 2

    elif scenario == "timing":

        features["closed_eye_time"] = 0.25

        features["perclos"] = 6.0

    elif scenario == "single_closure":

        features["blink_rate"] = 30.0

        features["perclos"] = 6.0

        features["long_closure_count"] = 1

    elif scenario == "normal":

        pass

    else:

        raise ValueError(
            f"Unknown scenario: {scenario}"
        )

    comparison = deviation.compare_parameters(

        current_features=features,

        baseline=baseline,

        observation_duration_seconds=300.0,

        valid_observation_seconds=300.0,

        known_state_seconds=300.0

    )

    if comparison["comparison_status"] != (
        "COMPARISON_COMPLETED"
    ):

        raise RuntimeError(
            "Synthetic comparison failed"
        )

    return comparison


# ==========================================================
# 6. SYNTHETIC EVENT UTILITIES
# ==========================================================

def make_event(event_id, end, closed_duration):

    return {

        "event_id": event_id,

        "start_time":
            end - closed_duration - 0.1,

        "end_time": end,

        "closed_eye_time": closed_duration

    }


def get_recent(
    baseline,
    events,
    timestamp,
    coverage=100.0
):

    return v3.calculate_recent_evidence(

        events=events,

        timestamp=timestamp,

        recent_coverage_percent=coverage,

        baseline_statistics=baseline["statistics"]

    )


def update(
    engine,
    comparison,
    baseline,
    events,
    timestamp,
    coverage=100.0
):

    evidence = get_recent(

        baseline,

        events,

        timestamp,

        coverage

    )

    return engine.update_statistics(

        comparison,

        timestamp,

        recent_evidence=evidence

    )


# ==========================================================
# 7. NORMAL BEHAVIOUR TEST
# ==========================================================

def test_normal_behaviour(baseline):

    print("\nTEST GROUP 1 - NORMAL BEHAVIOUR")
    print("-" * 70)

    engine = v3.DecisionEngine()

    comparison = create_comparison(

        baseline,

        "normal"

    )

    result = update(

        engine,

        comparison,

        baseline,

        [],

        300.0

    )

    check(

        "Normal baseline comparison",

        result["status"],

        "NORMAL"

    )

    check(

        "Normal persistence counter",

        result["consecutive_high_updates"],

        0

    )


# ==========================================================
# 8. CORRELATED EVIDENCE TEST
# ==========================================================

def test_correlated_evidence(baseline):

    print("\nTEST GROUP 2 - CORRELATED EVIDENCE")
    print("-" * 70)

    engine = v3.DecisionEngine()

    comparison = create_comparison(

        baseline,

        "correlated"

    )

    statuses = []

    for timestamp in [300.0, 305.0, 310.0]:

        result = update(

            engine,

            comparison,

            baseline,

            [],

            timestamp

        )

        statuses.append(result["status"])

    check(

        "Correlated evidence remains WARNING",

        statuses,

        ["WARNING", "WARNING", "WARNING"]

    )

    check(

        "Correlated evidence persistence remains zero",

        engine.consecutive_high_updates,

        0

    )


# ==========================================================
# 9. SINGLE HISTORICAL CLOSURE TEST
# ==========================================================

def test_single_closure(baseline):

    print("\nTEST GROUP 3 - SINGLE HISTORICAL CLOSURE")
    print("-" * 70)

    engine_v2 = v2.DecisionEngine()

    engine_v3 = v3.DecisionEngine()

    comparison = create_comparison(

        baseline,

        "single_closure"

    )

    events = [

        make_event(1, 326.0886, 5.7797)

    ]

    v2_statuses = []

    v3_statuses = []

    for timestamp in [

        330.0,

        335.0,

        340.0,

        345.0,

        350.0,

        355.0

    ]:

        old_result = engine_v2.update_statistics(

            comparison,

            timestamp

        )

        new_result = update(

            engine_v3,

            comparison,

            baseline,

            events,

            timestamp

        )

        v2_statuses.append(
            old_result["status"]
        )

        v3_statuses.append(
            new_result["status"]
        )

    check(

        "V2 reproduces delayed statistical alert",

        v2_statuses,

        [

            "WARNING",

            "WARNING",

            "ALERT",

            "ALERT",

            "ALERT",

            "ALERT"

        ]

    )

    check(

        "V3 prevents single-event escalation",

        v3_statuses,

        ["WARNING"] * 6

    )

    check(

        "Single event cannot increase V3 persistence",

        engine_v3.consecutive_high_updates,

        0

    )


# ==========================================================
# 10. REPEATED RECENT CLOSURE TEST
# ==========================================================

def test_repeated_closures(baseline):

    print("\nTEST GROUP 4 - REPEATED RECENT CLOSURES")
    print("-" * 70)

    engine = v3.DecisionEngine()

    comparison = create_comparison(

        baseline,

        "closure"

    )

    # Additional distinct events arrive over time.

    events = [

        make_event(1, 297.0, 2.0),

        make_event(2, 299.5, 2.0),

        make_event(3, 304.0, 2.0),

        make_event(4, 309.0, 2.0)

    ]

    statuses = []

    counters = []

    for timestamp in [

        300.0,

        305.0,

        310.0

    ]:

        result = update(

            engine,

            comparison,

            baseline,

            events,

            timestamp

        )

        statuses.append(result["status"])

        counters.append(

            result["consecutive_high_updates"]

        )

    check(

        "Repeated recent closures activate alert",

        statuses,

        ["WARNING", "WARNING", "ALERT"]

    )

    check(

        "Persistence increases correctly",

        counters,

        [1, 2, 3]

    )

    check(

        "Recent closure route active",

        result["recent_closure_route"],

        True

    )

    # No additional prolonged events are introduced.

    recovery_statuses = []

    for timestamp in [

        315.0,

        320.0,

        325.0

    ]:

        result = update(

            engine,

            comparison,

            baseline,

            events,

            timestamp

        )

        recovery_statuses.append(

            result["status"]

        )

    check(

        "Expired evidence permits recovery",

        recovery_statuses,

        ["ALERT", "WARNING", "WARNING"]

    )

    check(

        "Recovery resets persistence",

        engine.consecutive_high_updates,

        0

    )


# ==========================================================
# 11. RECENT TIMING ROUTE TEST
# ==========================================================

def test_recent_timing(baseline):

    print("\nTEST GROUP 5 - RECENT TIMING EVIDENCE")
    print("-" * 70)

    engine = v3.DecisionEngine()

    comparison = create_comparison(

        baseline,

        "timing"

    )

    events = [

        make_event(1, 297.0, 0.25),

        make_event(2, 299.0, 0.26),

        make_event(3, 304.0, 0.25),

        make_event(4, 309.0, 0.26)

    ]

    statuses = []

    for timestamp in [

        300.0,

        305.0,

        310.0

    ]:

        result = update(

            engine,

            comparison,

            baseline,

            events,

            timestamp

        )

        statuses.append(result["status"])

    check(

        "Recent timing route activates alert",

        statuses,

        ["WARNING", "WARNING", "ALERT"]

    )

    check(

        "Timing route correctly identified",

        result["recent_timing_route"],

        True

    )

    check(

        "Timing route does not require long closures",

        result["recent_evidence"][
            "recent_prolonged_closure_count"
        ],

        0

    )


# ==========================================================
# 12. DATA QUALITY AND TIMESTAMP TESTS
# ==========================================================

def test_quality_and_timestamps(baseline):

    print("\nTEST GROUP 6 - QUALITY AND TIMESTAMPS")
    print("-" * 70)

    comparison = create_comparison(

        baseline,

        "closure"

    )

    events = [

        make_event(1, 297.0, 2.0),

        make_event(2, 299.5, 2.0),

        make_event(3, 304.0, 2.0),

        make_event(4, 309.0, 2.0),

        make_event(5, 314.0, 2.0)

    ]

    engine = v3.DecisionEngine()

    result = update(

        engine,

        comparison,

        baseline,

        events,

        300.0,

        coverage=80.0

    )

    check(

        "Low recent coverage prevents escalation",

        result["qualifies_for_statistical_alert"],

        False

    )

    check(

        "Low recent coverage resets persistence",

        engine.consecutive_high_updates,

        0

    )

    engine = v3.DecisionEngine()

    stale_evidence = get_recent(

        baseline,

        events,

        300.0

    )

    result = engine.update_statistics(

        comparison,

        305.0,

        recent_evidence=stale_evidence

    )

    check(

        "Stale evidence rejected",

        result["recent_evidence_available"],

        False

    )

    engine = v3.DecisionEngine()

    result = engine.update_statistics(

        comparison,

        300.0

    )

    check(

        "Missing recent evidence prevents escalation",

        result["qualifies_for_statistical_alert"],

        False

    )

    engine = v3.DecisionEngine()

    update(

        engine,

        comparison,

        baseline,

        events,

        300.0

    )

    early_result = update(

        engine,

        comparison,

        baseline,

        events,

        301.0

    )

    check(

        "Premature statistical update rejected",

        early_result["update_accepted"],

        False

    )

    check(

        "Premature update preserves persistence",

        engine.consecutive_high_updates,

        1

    )

    result = update(

        engine,

        comparison,

        baseline,

        events,

        310.0

    )

    check(

        "Interrupted update sequence resets counter",

        result["consecutive_high_updates"],

        1

    )

    invalid_comparison = {

        "comparison_status":
            "INSUFFICIENT_COVERAGE"

    }

    result = engine.update_statistics(

        invalid_comparison,

        315.0,

        recent_evidence=None

    )

    check(

        "Invalid historical comparison rejected",

        result["status"],

        "INSUFFICIENT_DATA"

    )

    check(

        "Invalid comparison resets persistence",

        engine.consecutive_high_updates,

        0

    )


# ==========================================================
# 13. INDEPENDENT CLOSURE ALERT TEST
# ==========================================================

def test_immediate_alert(baseline):

    print("\nTEST GROUP 7 - INDEPENDENT CLOSURE ALERT")
    print("-" * 70)

    engine = v3.DecisionEngine()

    monitor = v3.ContinuousClosureMonitor(

        closed_threshold=0.1722364886663854,

        max_frame_gap=0.2

    )

    final = None

    for index in range(24):

        timestamp = index * 0.1

        closure_result = monitor.update(

            timestamp=timestamp,

            ear=0.05,

            valid_measurement=True

        )

        final = engine.final_decision(

            closure_result,

            timestamp

        )

    check(

        "Immediate alert works during warm-up",

        final["final_status"],

        "ALERT"

    )

    check(

        "Immediate alert reason preserved",

        final["reason"],

        "SUSTAINED_EYE_CLOSURE"

    )

    closure_result = monitor.update(

        timestamp=2.4,

        ear=0.30,

        valid_measurement=True

    )

    final = engine.final_decision(

        closure_result,

        2.4

    )

    check(

        "Immediate closure alert clears after reopening",

        final["final_status"],

        "WARMING_UP"

    )

    closure_result = monitor.update(

        timestamp=2.5,

        ear=None,

        valid_measurement=False

    )

    final = engine.final_decision(

        closure_result,

        2.5

    )

    check(

        "Missing eye measurement handled",

        final["final_status"],

        "INSUFFICIENT_DATA"

    )


# ==========================================================
# 14. FINAL DECISION INTEGRATION TEST
# ==========================================================

def test_final_decision_integration(baseline):

    print("\nTEST GROUP 8 - FINAL DECISION INTEGRATION")
    print("-" * 70)

    engine = v3.DecisionEngine()

    comparison = create_comparison(

        baseline,

        "closure"

    )

    events = [

        make_event(1, 297.0, 2.0),

        make_event(2, 299.5, 2.0),

        make_event(3, 304.0, 2.0),

        make_event(4, 309.0, 2.0)

    ]

    for timestamp in [

        300.0,

        305.0,

        310.0

    ]:

        update(

            engine,

            comparison,

            baseline,

            events,

            timestamp

        )

    monitor = v3.ContinuousClosureMonitor(

        closed_threshold=0.1722364886663854,

        max_frame_gap=0.2

    )

    closure_result = monitor.update(

        timestamp=310.0,

        ear=0.30,

        valid_measurement=True

    )

    final = engine.final_decision(

        closure_result,

        310.0

    )

    check(

        "Statistical alert reaches final decision",

        final["final_status"],

        "ALERT"

    )

    check(

        "Statistical alert reason preserved",

        final["reason"],

        "PERSISTENT_MULTI_GROUP_DEVIATION"

    )

    # Simulate a prolonged gap in statistical updates.

    closure_result = monitor.update(

        timestamp=318.0,

        ear=0.30,

        valid_measurement=True

    )

    final = engine.final_decision(

        closure_result,

        318.0

    )

    check(

        "Stale statistical alert is not retained",

        final["final_status"],

        "INSUFFICIENT_DATA"

    )


# ==========================================================
# 15. MAIN PROGRAM
# ==========================================================

def main():

    print("=" * 75)

    print(

        "STAGE 18.7.4.1 - COMPLETE "

        "DECISION ENGINE V3 TESTING"

    )

    print("=" * 75)

    original_hashes = capture_hashes()

    baseline = load_baseline()

    print(f"Participant: {PARTICIPANT_ID}")

    print("Baseline version: 2.0")

    print(f"Decision engine: {v3.ENGINE_VERSION}")

    print("Mode: SYNTHETIC OFFLINE TESTING")

    test_normal_behaviour(baseline)

    test_correlated_evidence(baseline)

    test_single_closure(baseline)

    test_repeated_closures(baseline)

    test_recent_timing(baseline)

    test_quality_and_timestamps(baseline)

    test_immediate_alert(baseline)

    test_final_decision_integration(baseline)

    final_hashes = capture_hashes()

    protected_files_unchanged = (

        original_hashes == final_hashes

    )

    check(

        "Protected files unchanged",

        protected_files_unchanged,

        True

    )

    passed_count = sum(

        test["passed"]

        for test in TEST_RESULTS

    )

    total_tests = len(TEST_RESULTS)

    all_tests_passed = (

        passed_count == total_tests

    )

    RESULTS.mkdir(

        parents=True,

        exist_ok=True

    )

    timestamp = datetime.now().strftime(

        "%Y%m%d_%H%M%S_%f"

    )

    report_file = RESULTS / (

        f"recovery_aware_engine_tests_"

        f"{timestamp}.json"

    )

    report = {

        "participant_id": PARTICIPANT_ID,

        "baseline_version": "2.0",

        "decision_engine_version": "3.0",

        "test_type":
            "SYNTHETIC_DECISION_SEQUENCE_TESTING",

        "tests": TEST_RESULTS,

        "tests_passed": passed_count,

        "total_tests": total_tests,

        "all_tests_passed": all_tests_passed,

        "protected_files_unchanged":
            protected_files_unchanged,

        "actual_recording_replay_completed":
            False,

        "runtime_integrated": False,

        "baseline_modified": False,

        "clinical_validation": False,

        "driving_validation": False

    }

    with report_file.open(

        "w",

        encoding="utf-8"

    ) as file:

        json.dump(

            report,

            file,

            indent=4,

            allow_nan=False

        )

    print("\nFINAL VERIFICATION")

    print("-" * 70)

    print(

        f"Tests passed: "

        f"{passed_count}/{total_tests}"

    )

    print(

        f"Protected files unchanged: "

        f"{protected_files_unchanged}"

    )

    print("Actual recording replay completed: False")

    print("Runtime integrated: False")

    print("Baseline modified: False")

    print(f"\nReport saved:\n{report_file}")

    if not all_tests_passed:

        raise AssertionError(

            "One or more decision sequence tests failed"

        )

    print("\n" + "=" * 75)

    print(

        "COMPLETE DECISION ENGINE V3 "

        "TESTING PASSED"

    )

    print("=" * 75)


if __name__ == "__main__":

    main()
#python src/58_recovery_aware_engine_testing.py