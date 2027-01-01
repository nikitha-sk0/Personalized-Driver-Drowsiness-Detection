
import importlib
import math
import json

from pathlib import Path
from datetime import datetime


# ==========================================================
# 1. PROJECT CONFIGURATION
# ==========================================================

PROJECT = Path(__file__).resolve().parents[1]

RESULTS = PROJECT / "results" / "Final_V2"

ENGINE_VERSION = "3.0"

RECENT_WINDOW_SECONDS = 15.0

MINIMUM_RECENT_COVERAGE = 90.0

MINIMUM_DISTINCT_LONG_CLOSURES = 2

MINIMUM_RECENT_SHORT_BLINKS = 2

PROLONGED_CLOSURE_THRESHOLD = 1.0

SHORT_CLOSURE_THRESHOLD = 0.5


# ==========================================================
# 2. IMPORT EXISTING VERIFIED MODULES
# ==========================================================

original = importlib.import_module(
    "42_decision_engine"
)

refined = importlib.import_module(
    "44_refined_decision_engine"
)

deviation = importlib.import_module(
    "39_deviation_engine"
)

UPDATE_INTERVAL = original.UPDATE_INTERVAL

REQUIRED_PERSISTENT_UPDATES = (
    original.REQUIRED_PERSISTENT_UPDATES
)

ContinuousClosureMonitor = (
    original.ContinuousClosureMonitor
)

EVIDENCE_GROUPS = original.EVIDENCE_GROUPS

FEATURE_DIRECTIONS = original.FEATURE_DIRECTIONS

calculate_feature_evidence = (
    original.calculate_feature_evidence
)

calculate_group_evidence = (
    original.calculate_group_evidence
)


# ==========================================================
# 3. RECENT EVIDENCE ANALYSIS
# ==========================================================

def calculate_recent_evidence(
    events,
    timestamp,
    recent_coverage_percent,
    baseline_statistics,
    window_seconds=RECENT_WINDOW_SECONDS
):

    timestamp = float(timestamp)

    window_seconds = float(window_seconds)

    coverage = float(recent_coverage_percent)

    if not math.isfinite(timestamp) or timestamp < 0:

        raise ValueError("Invalid timestamp")

    if (
        not math.isfinite(window_seconds)
        or window_seconds <= 0
    ):

        raise ValueError("Invalid recent window")

    if (
        not math.isfinite(coverage)
        or not 0 <= coverage <= 100
    ):

        raise ValueError("Invalid recent coverage")

    window_start = timestamp - window_seconds

    recent_events = []

    seen_events = set()

    for event in events:

        start = float(event["start_time"])

        end = float(event["end_time"])

        closed = float(event["closed_eye_time"])

        if not all(
            math.isfinite(v)
            for v in [start, end, closed]
        ):

            raise ValueError("Invalid event timing")

        if not (
            0 <= start <= end
            and 0 <= closed <= end - start + 0.00001
        ):

            raise ValueError("Invalid event duration")

        # Exclude future events and expired events.

        if not window_start < end <= timestamp:

            continue

        # Use timing identity to avoid counting the same
        # completed event more than once.

        identity = (
            round(start, 6),
            round(end, 6)
        )

        if identity in seen_events:

            continue

        seen_events.add(identity)

        recent_events.append({

            "event_id": event.get(
                "event_id",
                f"{start:.6f}_{end:.6f}"
            ),

            "start_time": start,

            "end_time": end,

            "closed_eye_time": closed

        })

    prolonged = [

        event for event in recent_events

        if event["closed_eye_time"]
        >= PROLONGED_CLOSURE_THRESHOLD

    ]

    short_blinks = [

        event for event in recent_events

        if event["closed_eye_time"]
        < SHORT_CLOSURE_THRESHOLD

    ]

    recent_quality_sufficient = (

        timestamp >= window_seconds

        and coverage >= MINIMUM_RECENT_COVERAGE

    )

    repeated_closure_evidence = (

        recent_quality_sufficient

        and len(prolonged)
        >= MINIMUM_DISTINCT_LONG_CLOSURES

    )

    recent_mean_closed_time = None

    recent_closed_time_score = None

    recent_timing_evidence = False

    # Compare the mean short-blink closed duration,
    # not a 15-second event count against a 300-second
    # baseline count.

    if (
        recent_quality_sufficient
        and len(short_blinks)
        >= MINIMUM_RECENT_SHORT_BLINKS
    ):

        recent_mean_closed_time = (

            sum(
                event["closed_eye_time"]
                for event in short_blinks
            )

            / len(short_blinks)

        )

        baseline_feature = baseline_statistics[
            "closed_eye_time"
        ]

        baseline_mean = float(
            baseline_feature["mean"]
        )

        baseline_sd = float(
            baseline_feature["standard_deviation"]
        )

        effective_scale = max(

            baseline_sd,

            deviation.MINIMUM_SCALES[
                "closed_eye_time"
            ]

        )

        recent_closed_time_score = (

            recent_mean_closed_time - baseline_mean

        ) / effective_scale

        recent_timing_evidence = (

            recent_closed_time_score

            >= deviation.HIGH_THRESHOLD

        )

    latest_event_age = None

    if prolonged:

        latest_event_age = timestamp - max(

            event["end_time"]

            for event in prolonged

        )

    return {

        "timestamp_seconds": timestamp,

        "window_seconds": window_seconds,

        "window_start": window_start,

        "recent_coverage_percent": coverage,

        "recent_quality_sufficient":
            recent_quality_sufficient,

        "recent_completed_events":
            len(recent_events),

        "recent_prolonged_closure_count":
            len(prolonged),

        "recent_prolonged_event_ids": [

            event["event_id"]

            for event in prolonged

        ],

        "recent_short_blink_count":
            len(short_blinks),

        "latest_prolonged_event_age_seconds":
            latest_event_age,

        "recent_mean_closed_eye_time":
            recent_mean_closed_time,

        "recent_closed_time_adjusted_score":
            recent_closed_time_score,

        "repeated_closure_evidence":
            repeated_closure_evidence,

        "recent_timing_evidence":
            recent_timing_evidence,

        "recent_abnormal_evidence": (

            repeated_closure_evidence

            or recent_timing_evidence

        )

    }


# ==========================================================
# 4. RECOVERY-AWARE DECISION ENGINE V3
# ==========================================================

class DecisionEngine(refined.DecisionEngine):

    def __init__(self):

        super().__init__()

        self.latest_recent_evidence = None

    def update_statistics(
        self,
        comparison,
        timestamp,
        recent_evidence=None
    ):

        # Preserve the previous V3 persistence count.
        # The parent engine performs existing comparison,
        # timestamp and evidence-group validation.

        previous_counter = (
            self.consecutive_high_updates
        )

        previous_timestamp = (
            self.last_update_timestamp
        )

        result = super().update_statistics(
            comparison,
            timestamp
        )

        # Preserve the original update-frequency rules.

        if not result.get("update_accepted", True):

            return result

        self.latest_recent_evidence = (
            recent_evidence
        )

        # Preserve invalid and incomplete data handling.

        if result["status"] in {

            "INSUFFICIENT_DATA",
            "WARMING_UP"

        }:

            self.consecutive_high_updates = 0

            result["decision_engine_version"] = (
                ENGINE_VERSION
            )

            result["recent_evidence"] = (
                recent_evidence
            )

            result["qualifies_for_statistical_alert"] = (
                False
            )

            return result

        # Reset persistence if the statistical update
        # sequence was interrupted.

        if previous_timestamp is not None:

            update_gap = (
                timestamp - previous_timestamp
            )

            if update_gap > UPDATE_INTERVAL * 1.5:

                previous_counter = 0

        feature_evidence = result.get(
            "feature_evidence", {}
        )

        group_evidence = result.get(
            "group_evidence", {}
        )

        high_groups = [

            group

            for group, score in group_evidence.items()

            if score == 2

        ]

        elevated_groups = [

            group

            for group, score in group_evidence.items()

            if score >= 1

        ]

        historical_long_closure = (

            feature_evidence.get(
                "long_closure_count"
            ) == 2

        )

        historical_closed_time = (

            feature_evidence.get(
                "closed_eye_time"
            ) == 2

        )

        recent_evidence_available = False

        recent_repeated_closures = False

        recent_timing_abnormality = False

        if recent_evidence is not None:

            evidence_timestamp = float(

                recent_evidence[
                    "timestamp_seconds"
                ]

            )

            # Reject stale evidence from another update.

            timestamp_matches = math.isclose(

                evidence_timestamp,

                timestamp,

                rel_tol=0.0,

                abs_tol=0.000001

            )

            window_matches = math.isclose(

                float(
                    recent_evidence["window_seconds"]
                ),

                RECENT_WINDOW_SECONDS,

                rel_tol=0.0,

                abs_tol=0.000001

            )

            recent_evidence_available = (

                timestamp_matches

                and window_matches

                and recent_evidence.get(

                    "recent_quality_sufficient",
                    False

                )

            )

            if recent_evidence_available:

                recent_repeated_closures = (

                    recent_evidence.get(

                        "repeated_closure_evidence",
                        False

                    )

                )

                recent_timing_abnormality = (

                    recent_evidence.get(

                        "recent_timing_evidence",
                        False

                    )

                )

        # Historical evidence must be corroborated by
        # the corresponding recent evidence.

        closure_route = (

            historical_long_closure

            and recent_repeated_closures

        )

        timing_route = (

            historical_closed_time

            and recent_timing_abnormality

        )

        corroborating_recent_evidence = (

            closure_route or timing_route

        )

        qualifies_for_alert = (

            len(high_groups) >= 2

            and recent_evidence_available

            and corroborating_recent_evidence

        )

        if qualifies_for_alert:

            self.consecutive_high_updates = (
                previous_counter + 1
            )

        else:

            self.consecutive_high_updates = 0

        # Historical deviation remains visible as
        # WARNING even when recent evidence expires.

        if (
            self.consecutive_high_updates
            >= REQUIRED_PERSISTENT_UPDATES
        ):

            self.statistical_status = "ALERT"

        elif elevated_groups:

            self.statistical_status = "WARNING"

        else:

            self.statistical_status = "NORMAL"

        self.latest_evidence = {

            **self.latest_evidence,

            "feature_evidence":
                feature_evidence,

            "group_evidence":
                group_evidence,

            "high_groups":
                high_groups,

            "elevated_groups":
                elevated_groups,

            "recent_evidence":
                recent_evidence,

            "recent_evidence_available":
                recent_evidence_available,

            "historical_long_closure_evidence":
                historical_long_closure,

            "historical_closed_time_evidence":
                historical_closed_time,

            "recent_closure_route":
                closure_route,

            "recent_timing_route":
                timing_route,

            "corroborating_recent_evidence":
                corroborating_recent_evidence,

            "qualifies_for_statistical_alert":
                qualifies_for_alert,

            "decision_engine_version":
                ENGINE_VERSION

        }

        final_result = {

            **result,

            **self.latest_evidence,

            "status":
                self.statistical_status,

            "update_accepted":
                True,

            "consecutive_high_updates":
                self.consecutive_high_updates

        }

        return final_result


# ==========================================================
# 5. SYNTHETIC TEST UTILITIES
# ==========================================================

def make_event(event_id, end, closed_duration):

    return {

        "event_id": event_id,

        "start_time":
            end - closed_duration - 0.1,

        "end_time": end,

        "closed_eye_time": closed_duration

    }


def make_baseline_statistics():

    return {

        "closed_eye_time": {

            "mean": 0.083194,

            "standard_deviation": 0.016667

        }

    }


# ==========================================================
# 6. RECENT EVIDENCE UNIT TESTS
# ==========================================================

def run_recent_evidence_tests():

    baseline = make_baseline_statistics()

    single_closure = make_event(
        1, 100.0, 3.0
    )

    second_closure = make_event(
        2, 108.0, 2.5
    )

    short_blink_1 = make_event(
        3, 105.0, 0.25
    )

    short_blink_2 = make_event(
        4, 107.0, 0.26
    )

    normal_blink_1 = make_event(
        5, 105.0, 0.08
    )

    normal_blink_2 = make_event(
        6, 107.0, 0.09
    )

    cases = [

        (
            "No recent events",
            [],
            110.0,
            100.0,
            "recent_abnormal_evidence",
            False
        ),

        (
            "One closure is not repeated evidence",
            [single_closure],
            110.0,
            100.0,
            "repeated_closure_evidence",
            False
        ),

        (
            "Two distinct recent closures",
            [single_closure, second_closure],
            110.0,
            100.0,
            "repeated_closure_evidence",
            True
        ),

        (
            "Duplicate event not counted twice",
            [single_closure, single_closure],
            110.0,
            100.0,
            "recent_prolonged_closure_count",
            1
        ),

        (
            "Future closure excluded",
            [second_closure],
            105.0,
            100.0,
            "recent_prolonged_closure_count",
            0
        ),

        (
            "Expired closure excluded",
            [single_closure],
            115.0,
            100.0,
            "recent_prolonged_closure_count",
            0
        ),

        (
            "Insufficient recent coverage",
            [single_closure, second_closure],
            110.0,
            80.0,
            "recent_abnormal_evidence",
            False
        ),

        (
            "Minimum coverage boundary",
            [single_closure, second_closure],
            110.0,
            90.0,
            "repeated_closure_evidence",
            True
        ),

        (
            "Elevated recent closed-eye timing",
            [short_blink_1, short_blink_2],
            110.0,
            100.0,
            "recent_timing_evidence",
            True
        ),

        (
            "Normal recent closed-eye timing",
            [normal_blink_1, normal_blink_2],
            110.0,
            100.0,
            "recent_timing_evidence",
            False
        ),

        (
            "Single short blink insufficient",
            [short_blink_1],
            110.0,
            100.0,
            "recent_timing_evidence",
            False
        ),

        (
            "Recent window still warming up",
            [],
            10.0,
            100.0,
            "recent_quality_sufficient",
            False
        ),

    ]

    test_results = []

    print("\nRECENT EVIDENCE UNIT TESTS")
    print("-" * 70)

    for (
        name,
        events,
        timestamp,
        coverage,
        field,
        expected
    ) in cases:

        result = calculate_recent_evidence(

            events,

            timestamp,

            coverage,

            baseline

        )

        actual = result[field]

        passed = actual == expected

        test_results.append({

            "test": name,

            "expected": expected,

            "actual": actual,

            "passed": passed

        })

        status = "PASS" if passed else "FAIL"

        print(f"[{status}] {name}")

    return test_results


# ==========================================================
# 7. INDEPENDENT CLOSURE MONITOR TEST
# ==========================================================

def test_independent_closure_monitor():

    monitor = ContinuousClosureMonitor(

        closed_threshold=0.1722364886663854,

        max_frame_gap=0.2

    )

    result = None

    for index in range(24):

        result = monitor.update(

            timestamp=index * 0.1,

            ear=0.05,

            valid_measurement=True

        )

    passed = (

        result["status"] == "CLOSURE_ALERT"

    )

    status = "PASS" if passed else "FAIL"

    print(
        f"[{status}] Independent sustained "
        f"closure alert preserved"
    )

    return {

        "test":
            "Independent sustained closure alert",

        "expected":
            "CLOSURE_ALERT",

        "actual":
            result["status"],

        "passed":
            passed

    }


# ==========================================================
# 8. MODULE PREFLIGHT
# ==========================================================

def main():

    print("=" * 75)

    print(
        "STAGE 18.7.3 - RECOVERY-AWARE "
        "DECISION ENGINE V3"
    )

    print("=" * 75)

    print(f"Engine version: {ENGINE_VERSION}")

    print(
        f"Recent observation window: "
        f"{RECENT_WINDOW_SECONDS:.0f} seconds"
    )

    print(
        f"Minimum recent coverage: "
        f"{MINIMUM_RECENT_COVERAGE:.0f}%"
    )

    print(
        f"Minimum distinct prolonged closures: "
        f"{MINIMUM_DISTINCT_LONG_CLOSURES}"
    )

    print(
        f"Minimum recent short blinks: "
        f"{MINIMUM_RECENT_SHORT_BLINKS}"
    )

    print(
        f"Statistical update interval: "
        f"{UPDATE_INTERVAL:.0f} seconds"
    )

    print(
        f"Required persistent updates: "
        f"{REQUIRED_PERSISTENT_UPDATES}"
    )

    print("\nMODULE COMPATIBILITY")
    print("-" * 70)

    checks = {

        "V3 inherits V2 decision engine":

            issubclass(
                DecisionEngine,
                refined.DecisionEngine
            ),

        "Independent closure monitor preserved":

            ContinuousClosureMonitor

            is original.ContinuousClosureMonitor,

        "Existing update interval preserved":

            UPDATE_INTERVAL == 5.0,

        "Existing persistence requirement preserved":

            REQUIRED_PERSISTENT_UPDATES == 3,

        "Existing final decision method preserved":

            DecisionEngine.final_decision

            is refined.DecisionEngine.final_decision

    }

    for name, passed in checks.items():

        status = "PASS" if passed else "FAIL"

        print(f"[{status}] {name}")

    if not all(checks.values()):

        raise RuntimeError(
            "Module compatibility check failed"
        )

    tests = run_recent_evidence_tests()

    print("\nINDEPENDENT CLOSURE MONITOR")
    print("-" * 70)

    tests.append(
        test_independent_closure_monitor()
    )

    passed_count = sum(

        test["passed"]

        for test in tests

    )

    all_tests_passed = (

        passed_count == len(tests)

    )

    RESULTS.mkdir(

        parents=True,

        exist_ok=True

    )

    timestamp = datetime.now().strftime(

        "%Y%m%d_%H%M%S_%f"

    )

    report_file = RESULTS / (

        f"recovery_aware_engine_preflight_"
        f"{timestamp}.json"

    )

    report = {

        "engine_version": ENGINE_VERSION,

        "recent_window_seconds":
            RECENT_WINDOW_SECONDS,

        "minimum_recent_coverage_percent":
            MINIMUM_RECENT_COVERAGE,

        "minimum_distinct_long_closures":
            MINIMUM_DISTINCT_LONG_CLOSURES,

        "minimum_recent_short_blinks":
            MINIMUM_RECENT_SHORT_BLINKS,

        "update_interval_seconds":
            UPDATE_INTERVAL,

        "required_persistent_updates":
            REQUIRED_PERSISTENT_UPDATES,

        "compatibility_checks": checks,

        "unit_tests": tests,

        "tests_passed": passed_count,

        "total_tests": len(tests),

        "all_tests_passed": all_tests_passed,

        "full_decision_replay_completed": False,

        "runtime_integrated": False,

        "baseline_modified": False,

        "clinical_validation": False,

        "driving_validation": False,

        "limitations": [

            "Recent window and event thresholds "
            "are experimental.",

            "Recent timing comparison is provisional.",

            "Recent coverage must be supplied by "
            "a verified runtime or replay module.",

            "Full decision engine sequence tests "
            "are still required.",

            "The rules may suppress genuine "
            "drowsiness-related alerts."

        ]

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

        f"Compatibility checks: "

        f"{sum(checks.values())}/{len(checks)}"

    )

    print(

        f"Unit tests passed: "

        f"{passed_count}/{len(tests)}"

    )

    print("Runtime integrated: False")

    print("Baseline modified: False")

    print("Full decision replay completed: False")

    print(f"\nReport saved:\n{report_file}")

    if not all_tests_passed:

        raise AssertionError(

            "One or more unit tests failed"

        )

    print("\n" + "=" * 75)

    print(
        "RECOVERY-AWARE DECISION ENGINE V3 "
        "PREFLIGHT PASSED"
    )

    print("=" * 75)


if __name__ == "__main__":

    main()

#python src/57_recovery_aware_decision_engine.py