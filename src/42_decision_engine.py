
import math
import json
import importlib

from pathlib import Path
from datetime import datetime


# ==========================================================
# 1. PROJECT CONFIGURATION
# ==========================================================

PROJECT = Path(__file__).resolve().parents[1]
RESULTS = PROJECT / "results"

PARTICIPANT_ID = "P001"

UPDATE_INTERVAL = 5.0
REQUIRED_PERSISTENT_UPDATES = 3

CLOSURE_WARNING_SECONDS = 1.0
CLOSURE_ALERT_SECONDS = 2.0

baseline_module = importlib.import_module(
    "38_baseline_loading"
)

engine_module = importlib.import_module(
    "39_deviation_engine"
)

load_personalized_baseline = (
    baseline_module.load_personalized_baseline
)

compare_parameters = (
    engine_module.compare_parameters
)


# ==========================================================
# 2. EVIDENCE GROUPS
# ==========================================================

EVIDENCE_GROUPS = {

    "blink_timing": [
        "blink_duration",
        "eye_closing_time",
        "eye_reopening_time",
        "closed_eye_time"
    ],

    "closure_behaviour": [
        "long_closure_count",
        "perclos"
    ],

    "blink_pattern": [
        "blink_rate",
        "blink_variability"
    ]
}


# ==========================================================
# 3. FEATURE DIRECTION RULES
# ==========================================================

FEATURE_DIRECTIONS = {

    "blink_duration": "INCREASE",

    "eye_closing_time": "INCREASE",

    "eye_reopening_time": "INCREASE",

    "closed_eye_time": "INCREASE",

    "long_closure_count": "INCREASE",

    "blink_rate": "BOTH",

    "blink_variability": "INCREASE",

    "perclos": "INCREASE"
}


# ==========================================================
# 4. INDEPENDENT CONTINUOUS CLOSURE MONITOR
# ==========================================================

class ContinuousClosureMonitor:

    def __init__(
        self,
        closed_threshold,
        max_frame_gap=0.2
    ):

        self.closed_threshold = float(
            closed_threshold
        )

        self.max_frame_gap = float(
            max_frame_gap
        )

        self.closure_start = None

        self.previous_timestamp = None

    def reset(self):

        self.closure_start = None

        self.previous_timestamp = None

    def update(
        self,
        timestamp,
        ear,
        valid_measurement=True
    ):

        timestamp = float(timestamp)

        if not math.isfinite(timestamp):

            self.reset()

            return {
                "status": "INSUFFICIENT_DATA",
                "closure_duration_seconds": None
            }

        # Reject missing or invalid EAR measurements.

        if (
            not valid_measurement
            or ear is None
            or not isinstance(ear, (int, float))
            or isinstance(ear, bool)
            or not math.isfinite(ear)
            or ear < 0
        ):

            self.reset()

            return {
                "status": "INSUFFICIENT_DATA",
                "closure_duration_seconds": None
            }

        # Do not assume the eyes remained closed
        # during missing frames or invalid time gaps.

        if self.previous_timestamp is not None:

            gap = (
                timestamp - self.previous_timestamp
            )

            if (
                gap <= 0
                or gap > self.max_frame_gap
            ):

                self.reset()

                self.previous_timestamp = timestamp

                if ear <= self.closed_threshold:

                    self.closure_start = timestamp

                return {
                    "status": "INSUFFICIENT_DATA",
                    "closure_duration_seconds": None
                }

        self.previous_timestamp = timestamp

        # Eye is not below the closure threshold.

        if ear > self.closed_threshold:

            self.closure_start = None

            return {
                "status": "NO_SUSTAINED_CLOSURE",
                "closure_duration_seconds": 0.0
            }

        # Start measuring continuous low EAR.

        if self.closure_start is None:

            self.closure_start = timestamp

        duration = (
            timestamp - self.closure_start
        )

        if duration >= CLOSURE_ALERT_SECONDS:

            status = "CLOSURE_ALERT"

        elif duration >= CLOSURE_WARNING_SECONDS:

            status = "CLOSURE_WARNING"

        else:

            status = "CLOSURE_IN_PROGRESS"

        return {
            "status": status,
            "closure_duration_seconds": duration
        }


# ==========================================================
# 5. CALCULATE INDIVIDUAL FEATURE EVIDENCE
# ==========================================================

def calculate_feature_evidence(
    feature_name,
    result
):

    classification = result["classification"]

    direction = result["direction"]

    direction_rule = FEATURE_DIRECTIONS[
        feature_name
    ]

    if classification == "INSUFFICIENT_DATA":

        return None

    if feature_name == "long_closure_count":

        if classification == "LONG_CLOSURE_INCREASE":

            return 2

        return 0

    # Ignore decreases for increase-only features.

    if (
        direction_rule == "INCREASE"
        and direction != "INCREASED"
    ):

        return 0

    if classification == "HIGH_DEVIATION":

        return 2

    if classification == "MODERATE_DEVIATION":

        return 1

    return 0


# ==========================================================
# 6. GROUP RELATED FEATURE EVIDENCE
# ==========================================================

def calculate_group_evidence(comparison):

    feature_results = comparison.get(
        "feature_results", {}
    )

    feature_evidence = {}

    for name, result in feature_results.items():

        feature_evidence[name] = (
            calculate_feature_evidence(
                name,
                result
            )
        )

    group_evidence = {}

    for group_name, members in (
        EVIDENCE_GROUPS.items()
    ):

        available_scores = [

            feature_evidence[name]

            for name in members

            if (
                name in feature_evidence
                and feature_evidence[name] is not None
            )
        ]

        if not available_scores:

            group_evidence[group_name] = None

        else:

            # Use the strongest feature in each group
            # rather than adding correlated features.

            group_evidence[group_name] = max(
                available_scores
            )

    return feature_evidence, group_evidence


# ==========================================================
# 7. REUSABLE MULTI-PARAMETER DECISION ENGINE
# ==========================================================

class DecisionEngine:

    def __init__(self):

        self.consecutive_high_updates = 0

        self.last_update_timestamp = None

        self.statistical_status = "WARMING_UP"

        self.latest_evidence = {}

    def reset_persistence(self):

        self.consecutive_high_updates = 0

    # ------------------------------------------------------
    # Update statistical decision every five seconds
    # ------------------------------------------------------

    def update_statistics(
        self,
        comparison,
        timestamp
    ):

        timestamp = float(timestamp)

        if not math.isfinite(timestamp):

            raise ValueError(
                "Invalid statistical update timestamp."
            )

        if self.last_update_timestamp is not None:

            gap = (
                timestamp - self.last_update_timestamp
            )

            if gap <= 0:

                raise ValueError(
                    "Statistical timestamps must increase."
                )

            # Prevent repeated calls from artificially
            # increasing persistence.

            if gap < UPDATE_INTERVAL - 0.01:

                return {
                    "status": self.statistical_status,
                    "update_accepted": False,
                    "reason": "UPDATE_TOO_EARLY",
                    "consecutive_high_updates": (
                        self.consecutive_high_updates
                    )
                }

            # A missed update breaks persistence.

            if gap > UPDATE_INTERVAL * 1.5:

                self.reset_persistence()

        self.last_update_timestamp = timestamp

        comparison_status = comparison.get(
            "comparison_status"
        )

        # Do not classify an incomplete window as normal.

        if comparison_status == "WINDOW_WARMING_UP":

            self.reset_persistence()

            self.statistical_status = "WARMING_UP"

            self.latest_evidence = {}

            return self.get_statistical_result()

        if comparison_status != "COMPARISON_COMPLETED":

            self.reset_persistence()

            self.statistical_status = "INSUFFICIENT_DATA"

            self.latest_evidence = {}

            return self.get_statistical_result()

        expected_features = set(FEATURE_DIRECTIONS)

        actual_features = set(
            comparison.get("feature_results", {})
        )

        if actual_features != expected_features:

            self.reset_persistence()

            self.statistical_status = "INSUFFICIENT_DATA"

            self.latest_evidence = {}

            return self.get_statistical_result()

        feature_evidence, group_evidence = (
            calculate_group_evidence(comparison)
        )

        if any(
            value is None
            for value in feature_evidence.values()
        ):

            self.reset_persistence()

            self.statistical_status = "INSUFFICIENT_DATA"

            self.latest_evidence = {}

            return self.get_statistical_result()

        high_groups = [

            name

            for name, score in group_evidence.items()

            if score == 2
        ]

        elevated_groups = [

            name

            for name, score in group_evidence.items()

            if score is not None and score >= 1
        ]

        self.latest_evidence = {

            "feature_evidence": feature_evidence,

            "group_evidence": group_evidence,

            "high_groups": high_groups,

            "elevated_groups": elevated_groups
        }

        # --------------------------------------------------
        # Persistence rule
        # --------------------------------------------------

        if len(high_groups) >= 2:

            self.consecutive_high_updates += 1

        else:

            self.reset_persistence()

        # --------------------------------------------------
        # Statistical decision
        # --------------------------------------------------

        if (
            self.consecutive_high_updates
            >= REQUIRED_PERSISTENT_UPDATES
        ):

            self.statistical_status = "ALERT"

        elif elevated_groups:

            self.statistical_status = "WARNING"

        else:

            self.statistical_status = "NORMAL"

        return self.get_statistical_result()

    # ------------------------------------------------------
    # Return current statistical decision
    # ------------------------------------------------------

    def get_statistical_result(self):

        return {
            "status": self.statistical_status,
            "update_accepted": True,
            "consecutive_high_updates": (
                self.consecutive_high_updates
            ),
            **self.latest_evidence
        }

    # ------------------------------------------------------
    # Combine immediate and statistical decisions
    # ------------------------------------------------------

    def final_decision(
        self,
        closure_result,
        current_timestamp
    ):

        closure_status = closure_result["status"]

        statistical_status = self.statistical_status

        # Old statistical results must not remain
        # active indefinitely.

        if self.last_update_timestamp is not None:

            age = (
                current_timestamp
                - self.last_update_timestamp
            )

            if (
                age < 0
                or age > UPDATE_INTERVAL * 1.5
            ):

                statistical_status = "INSUFFICIENT_DATA"

                self.reset_persistence()

        # Immediate closure alert has highest priority.

        if closure_status == "CLOSURE_ALERT":

            final_status = "ALERT"

            reason = "SUSTAINED_EYE_CLOSURE"

        elif closure_status == "INSUFFICIENT_DATA":

            final_status = "INSUFFICIENT_DATA"

            reason = "CURRENT_MEASUREMENT_UNAVAILABLE"

        elif statistical_status == "ALERT":

            final_status = "ALERT"

            reason = "PERSISTENT_MULTI_GROUP_DEVIATION"

        elif closure_status == "CLOSURE_WARNING":

            final_status = "WARNING"

            reason = "CONTINUOUS_LOW_EAR"

        elif statistical_status == "WARNING":

            final_status = "WARNING"

            reason = "PERSONALIZED_PARAMETER_DEVIATION"

        elif statistical_status == "INSUFFICIENT_DATA":

            final_status = "INSUFFICIENT_DATA"

            reason = "STATISTICAL_DATA_UNAVAILABLE"

        elif statistical_status == "WARMING_UP":

            final_status = "WARMING_UP"

            reason = "OBSERVATION_WINDOW_NOT_READY"

        else:

            final_status = "NORMAL"

            reason = "NO_ELEVATED_EVIDENCE"

        return {
            "final_status": final_status,
            "reason": reason,
            "statistical_status": statistical_status,
            "closure_status": closure_status,
            "closure_duration_seconds": (
                closure_result.get(
                    "closure_duration_seconds"
                )
            ),
            "consecutive_high_updates": (
                self.consecutive_high_updates
            ),
            "drowsiness_confirmed": False,
            "audible_alert_triggered": False
        }


# ==========================================================
# 8. TESTING HELPERS
# ==========================================================

def require(condition, message):

    if not condition:

        raise AssertionError(message)


def normal_features(baseline):

    return {

        name: values["mean"]

        for name, values in
        baseline["statistics"].items()
    }


def compare(features, baseline):

    return compare_parameters(
        current_features=features,
        baseline=baseline,
        observation_duration_seconds=300,
        valid_observation_seconds=300,
        known_state_seconds=300
    )


# ==========================================================
# 9. AUTOMATED DECISION ENGINE TESTS
# ==========================================================

def run_tests(baseline):

    results = []

    normal = normal_features(baseline)

    normal_comparison = compare(
        normal,
        baseline
    )

    elevated = normal.copy()

    elevated["blink_duration"] = 0.250

    elevated["closed_eye_time"] = 0.190

    elevated["perclos"] = 8.0

    elevated["blink_rate"] = 18.0

    elevated_comparison = compare(
        elevated,
        baseline
    )

    closed_threshold = baseline[
        "configuration"
    ]["closed_threshold"]

    max_gap = baseline[
        "configuration"
    ]["max_frame_gap_seconds"]

    low_ear = closed_threshold * 0.5

    high_ear = baseline[
        "configuration"
    ]["open_threshold"] * 1.2

    def new_monitor():

        return ContinuousClosureMonitor(
            closed_threshold,
            max_gap
        )

    def execute(name, function):

        try:

            function()

            results.append({
                "test": name,
                "passed": True
            })

            print("[PASS]", name)

        except Exception as error:

            results.append({
                "test": name,
                "passed": False,
                "error": str(error)
            })

            print("[FAIL]", name, "-", error)

    # ------------------------------------------------------
    # TEST 1: Normal reference values
    # ------------------------------------------------------

    def test_normal():

        engine = DecisionEngine()

        result = engine.update_statistics(
            normal_comparison,
            300
        )

        require(
            result["status"] == "NORMAL",
            "Expected NORMAL."
        )

    execute(
        "Normal baseline behaviour",
        test_normal
    )

    # ------------------------------------------------------
    # TEST 2: Warm-up state
    # ------------------------------------------------------

    def test_warmup():

        engine = DecisionEngine()

        result = engine.final_decision(
            {
                "status": "NO_SUSTAINED_CLOSURE",
                "closure_duration_seconds": 0
            },
            30
        )

        require(
            result["final_status"] == "WARMING_UP",
            "Expected WARMING_UP."
        )

    execute(
        "Observation window warm-up",
        test_warmup
    )

    # ------------------------------------------------------
    # TEST 3: One elevated group
    # ------------------------------------------------------

    def test_single_group():

        features = normal.copy()

        features["blink_duration"] = 0.250

        features["closed_eye_time"] = 0.190

        engine = DecisionEngine()

        result = engine.update_statistics(
            compare(features, baseline),
            300
        )

        require(
            result["status"] == "WARNING",
            "Expected WARNING."
        )

        require(
            len(result["high_groups"]) == 1,
            "Related parameters counted separately."
        )

    execute(
        "Related feature grouping",
        test_single_group
    )

    # ------------------------------------------------------
    # TEST 4: First high update
    # ------------------------------------------------------

    def test_first_high_update():

        engine = DecisionEngine()

        result = engine.update_statistics(
            elevated_comparison,
            300
        )

        require(
            result["status"] == "WARNING",
            "Alert triggered too early."
        )

        require(
            result["consecutive_high_updates"] == 1,
            "Incorrect persistence count."
        )

    execute(
        "First elevated update",
        test_first_high_update
    )

    # ------------------------------------------------------
    # TEST 5: Persistent multi-group deviation
    # ------------------------------------------------------

    def test_persistent_alert():

        engine = DecisionEngine()

        for timestamp in [300, 305, 310]:

            result = engine.update_statistics(
                elevated_comparison,
                timestamp
            )

        require(
            result["status"] == "ALERT",
            "Persistent alert not generated."
        )

    execute(
        "Persistent multi-group alert",
        test_persistent_alert
    )

    # ------------------------------------------------------
    # TEST 6: Recovery
    # ------------------------------------------------------

    def test_recovery():

        engine = DecisionEngine()

        for timestamp in [300, 305, 310]:

            engine.update_statistics(
                elevated_comparison,
                timestamp
            )

        result = engine.update_statistics(
            normal_comparison,
            315
        )

        require(
            result["status"] == "NORMAL",
            "Normal recovery failed."
        )

        require(
            result["consecutive_high_updates"] == 0,
            "Persistence was not reset."
        )

    execute(
        "Recovery and persistence reset",
        test_recovery
    )

    # ------------------------------------------------------
    # TEST 7: Missing feature
    # ------------------------------------------------------

    def test_missing_feature():

        features = normal.copy()

        features["blink_duration"] = None

        engine = DecisionEngine()

        result = engine.update_statistics(
            compare(features, baseline),
            300
        )

        require(
            result["status"] == "INSUFFICIENT_DATA",
            "Missing feature treated as normal."
        )

    execute(
        "Missing feature handling",
        test_missing_feature
    )

    # ------------------------------------------------------
    # TEST 8: Deviation direction
    # ------------------------------------------------------

    def test_direction():

        features = normal.copy()

        features["perclos"] = 0.1

        engine = DecisionEngine()

        result = engine.update_statistics(
            compare(features, baseline),
            300
        )

        require(
            result["feature_evidence"]["perclos"] == 0,
            "Decrease incorrectly counted."
        )

    execute(
        "Feature direction filtering",
        test_direction
    )

    # ------------------------------------------------------
    # TEST 9: Short blink
    # ------------------------------------------------------

    def test_short_blink():

        monitor = new_monitor()

        for i in range(4):

            result = monitor.update(
                i / 10,
                low_ear
            )

        require(
            result["status"] == "CLOSURE_IN_PROGRESS",
            "Short blink generated warning."
        )

        result = monitor.update(
            0.4,
            high_ear
        )

        require(
            result["closure_duration_seconds"] == 0,
            "Closure duration was not reset."
        )

    execute(
        "Short blink without warning",
        test_short_blink
    )

    # ------------------------------------------------------
    # TEST 10: Continuous closure warning
    # ------------------------------------------------------

    def test_closure_warning():

        monitor = new_monitor()

        for i in range(13):

            result = monitor.update(
                i / 10,
                low_ear
            )

        require(
            result["status"] == "CLOSURE_WARNING",
            "Closure warning failed."
        )

    execute(
        "Continuous closure warning",
        test_closure_warning
    )

    # ------------------------------------------------------
    # TEST 11: Continuous closure alert
    # ------------------------------------------------------

    def test_closure_alert():

        monitor = new_monitor()

        for i in range(23):

            result = monitor.update(
                i / 10,
                low_ear
            )

        require(
            result["status"] == "CLOSURE_ALERT",
            "Closure alert failed."
        )

    execute(
        "Continuous closure alert",
        test_closure_alert
    )

    # ------------------------------------------------------
    # TEST 12: Immediate alert during warm-up
    # ------------------------------------------------------

    def test_immediate_alert():

        monitor = new_monitor()

        engine = DecisionEngine()

        for i in range(23):

            closure = monitor.update(
                i / 10,
                low_ear
            )

        result = engine.final_decision(
            closure,
            2.2
        )

        require(
            result["final_status"] == "ALERT",
            "Warm-up blocked immediate closure alert."
        )

    execute(
        "Immediate alert during warm-up",
        test_immediate_alert
    )

    # ------------------------------------------------------
    # TEST 13: Missing eye measurement
    # ------------------------------------------------------

    def test_invalid_eye_measurement():

        monitor = new_monitor()

        monitor.update(0, low_ear)

        result = monitor.update(
            0.1,
            None,
            False
        )

        require(
            result["status"] == "INSUFFICIENT_DATA",
            "Missing EAR was accepted."
        )

        require(
            monitor.closure_start is None,
            "Invalid measurement did not reset closure."
        )

    execute(
        "Missing EAR measurement",
        test_invalid_eye_measurement
    )

    # ------------------------------------------------------
    # TEST 14: Frame gap
    # ------------------------------------------------------

    def test_frame_gap():

        monitor = new_monitor()

        monitor.update(0, low_ear)

        result = monitor.update(
            3.0,
            low_ear
        )

        require(
            result["status"] == "INSUFFICIENT_DATA",
            "Missing interval counted as closure."
        )

        require(
            monitor.closure_start == 3.0,
            "Closure timing did not restart."
        )

    execute(
        "Frame-gap closure protection",
        test_frame_gap
    )

    # ------------------------------------------------------
    # TEST 15: Early repeated statistical update
    # ------------------------------------------------------

    def test_early_update():

        engine = DecisionEngine()

        engine.update_statistics(
            elevated_comparison,
            300
        )

        result = engine.update_statistics(
            elevated_comparison,
            301
        )

        require(
            result["update_accepted"] is False,
            "Early update was accepted."
        )

        require(
            result["consecutive_high_updates"] == 1,
            "Persistence increased too quickly."
        )

    execute(
        "Early update protection",
        test_early_update
    )

    # ------------------------------------------------------
    # TEST 16: Stale statistical decision
    # ------------------------------------------------------

    def test_stale_statistics():

        engine = DecisionEngine()

        engine.update_statistics(
            normal_comparison,
            300
        )

        result = engine.final_decision(
            {
                "status": "NO_SUSTAINED_CLOSURE",
                "closure_duration_seconds": 0
            },
            320
        )

        require(
            result["final_status"] == "INSUFFICIENT_DATA",
            "Stale decision remained active."
        )

    execute(
        "Stale statistical decision protection",
        test_stale_statistics
    )

    # ------------------------------------------------------
    # TEST 17: Missed statistical update
    # ------------------------------------------------------

    def test_missed_update():

        engine = DecisionEngine()

        engine.update_statistics(
            elevated_comparison,
            300
        )

        engine.update_statistics(
            elevated_comparison,
            305
        )

        result = engine.update_statistics(
            elevated_comparison,
            320
        )

        require(
            result["consecutive_high_updates"] == 1,
            "Missed update did not reset persistence."
        )

    execute(
        "Missed update persistence reset",
        test_missed_update
    )

    # ------------------------------------------------------
    # TEST 18: Zero-variance closure count
    # ------------------------------------------------------

    def test_long_closure_count():

        features = normal.copy()

        features["long_closure_count"] = 2

        engine = DecisionEngine()

        result = engine.update_statistics(
            compare(features, baseline),
            300
        )

        require(
            result["group_evidence"][
                "closure_behaviour"
            ] == 2,
            "Closure count evidence not detected."
        )

        require(
            result["status"] == "WARNING",
            "Incorrect completed-closure decision."
        )

    execute(
        "Zero-variance closure count evidence",
        test_long_closure_count
    )

    return results


# ==========================================================
# 10. MAIN PROGRAM
# ==========================================================

def main():

    print("=" * 65)

    print("MULTI-PARAMETER DECISION ENGINE")

    print("=" * 65)

    print("Participant:", PARTICIPANT_ID)

    print("Mode: OFFLINE SOFTWARE TESTING")

    print("Webcam required: No")

    baseline = load_personalized_baseline(
        PARTICIPANT_ID,
        verbose=False
    )

    print("\n[PASS] Personalized baseline loaded.")

    print("\n--- DECISION CONFIGURATION ---")

    print(
        "Evidence groups:",
        len(EVIDENCE_GROUPS)
    )

    print(
        "Statistical update interval:",
        UPDATE_INTERVAL
    )

    print(
        "Required persistent updates:",
        REQUIRED_PERSISTENT_UPDATES
    )

    print(
        "Closure warning duration:",
        CLOSURE_WARNING_SECONDS
    )

    print(
        "Closure alert duration:",
        CLOSURE_ALERT_SECONDS
    )

    print("\n--- AUTOMATED TESTS ---")

    test_results = run_tests(baseline)

    passed = sum(
        result["passed"]
        for result in test_results
    )

    total = len(test_results)

    failed = total - passed

    RESULTS.mkdir(
        parents=True,
        exist_ok=True
    )

    timestamp = datetime.now().strftime(
        "%Y%m%d_%H%M%S_%f"
    )

    report_path = (
        RESULTS
        / f"decision_engine_tests_{PARTICIPANT_ID}_{timestamp}.json"
    )

    report = {
        "participant_id": PARTICIPANT_ID,
        "created_at": datetime.now().isoformat(),
        "baseline_sha256": baseline["baseline_sha256"],
        "evidence_groups": EVIDENCE_GROUPS,
        "feature_directions": FEATURE_DIRECTIONS,
        "update_interval_seconds": UPDATE_INTERVAL,
        "required_persistent_updates": (
            REQUIRED_PERSISTENT_UPDATES
        ),
        "closure_warning_seconds": (
            CLOSURE_WARNING_SECONDS
        ),
        "closure_alert_seconds": (
            CLOSURE_ALERT_SECONDS
        ),
        "total_tests": total,
        "passed_tests": passed,
        "failed_tests": failed,
        "all_tests_passed": failed == 0,
        "test_results": test_results,
        "synthetic_measurements_used": True,
        "decision_rules_validated": False,
        "clinical_validation": False,
        "driving_validation": False
    }

    with open(
        report_path,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            report,
            file,
            indent=4,
            allow_nan=False
        )

    print("\n" + "=" * 65)

    print("DECISION ENGINE TEST SUMMARY")

    print("=" * 65)

    print("Total tests:", total)

    print("Passed tests:", passed)

    print("Failed tests:", failed)

    print(
        f"Pass percentage: {passed / total * 100:.2f}%"
    )

    print("\nEvidence grouping: Implemented")

    print("Direction filtering: Implemented")

    print("Persistence checking: Implemented")

    print("Independent closure monitoring: Implemented")

    print("Missing-data protection: Implemented")

    print("Audible alert: Not implemented yet")

    print("Actual drowsiness validated: No")

    print(f"\nReport saved: {report_path}")

    if failed == 0:

        print("\nALL DECISION ENGINE TESTS PASSED")

        print(
            "\nNEXT STEP: Stage 17.6 - "
            "Real-Time Integration"
        )

    else:

        print("\nDECISION ENGINE TESTING FAILED")

        raise SystemExit(1)


if __name__ == "__main__":

    main()
#python -m py_compile src/42_decision_engine.py
#python src/42_decision_engine.py