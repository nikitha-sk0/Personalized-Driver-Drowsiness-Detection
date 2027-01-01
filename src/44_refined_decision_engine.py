
import json
import math
import hashlib
import importlib

from pathlib import Path
from datetime import datetime


# ==========================================================
# 1. PROJECT CONFIGURATION
# ==========================================================

PROJECT = Path(__file__).resolve().parents[1]
RESULTS = PROJECT / "results"

PARTICIPANT_ID = "P001"

REPLAY_SESSION_ID = "20261210_140130_414154"

ENGINE_VERSION = "2.0"


# ==========================================================
# 2. IMPORT ORIGINAL DECISION ENGINE
# ==========================================================

original = importlib.import_module("42_decision_engine")

OriginalDecisionEngine = original.DecisionEngine

ContinuousClosureMonitor = original.ContinuousClosureMonitor

load_personalized_baseline = (
    original.load_personalized_baseline
)

compare_parameters = original.compare_parameters

calculate_group_evidence = (
    original.calculate_group_evidence
)

calculate_feature_evidence = (
    original.calculate_feature_evidence
)

EVIDENCE_GROUPS = original.EVIDENCE_GROUPS

FEATURE_DIRECTIONS = original.FEATURE_DIRECTIONS

UPDATE_INTERVAL = original.UPDATE_INTERVAL

REQUIRED_PERSISTENT_UPDATES = (
    original.REQUIRED_PERSISTENT_UPDATES
)

CLOSURE_WARNING_SECONDS = (
    original.CLOSURE_WARNING_SECONDS
)

CLOSURE_ALERT_SECONDS = (
    original.CLOSURE_ALERT_SECONDS
)


# ==========================================================
# 3. REFINED DECISION ENGINE
# ==========================================================

class DecisionEngine(OriginalDecisionEngine):

    def update_statistics(self, comparison, timestamp):

        timestamp = float(timestamp)

        if not math.isfinite(timestamp):

            raise ValueError(
                "Invalid statistical update timestamp."
            )

        # --------------------------------------------------
        # Protect statistical update timing
        # --------------------------------------------------

        if self.last_update_timestamp is not None:

            gap = timestamp - self.last_update_timestamp

            if gap <= 0:

                raise ValueError(
                    "Statistical timestamps must increase."
                )

            if gap < UPDATE_INTERVAL - 0.01:

                return {
                    "status": self.statistical_status,
                    "update_accepted": False,
                    "reason": "UPDATE_TOO_EARLY",
                    "consecutive_high_updates":
                        self.consecutive_high_updates
                }

            if gap > UPDATE_INTERVAL * 1.5:

                self.reset_persistence()

        self.last_update_timestamp = timestamp

        comparison_status = comparison.get(
            "comparison_status"
        )

        # --------------------------------------------------
        # Handle observation window warm-up
        # --------------------------------------------------

        if comparison_status == "WINDOW_WARMING_UP":

            self.reset_persistence()

            self.statistical_status = "WARMING_UP"

            self.latest_evidence = {}

            return self.get_statistical_result()

        # --------------------------------------------------
        # Reject incomplete comparisons
        # --------------------------------------------------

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

        # --------------------------------------------------
        # Calculate existing feature and group evidence
        # --------------------------------------------------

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

        # --------------------------------------------------
        # NEW: Corroborating closure evidence
        # --------------------------------------------------

        corroborating_features = []

        if feature_evidence["closed_eye_time"] == 2:

            corroborating_features.append(
                "closed_eye_time"
            )

        if feature_evidence["long_closure_count"] == 2:

            corroborating_features.append(
                "long_closure_count"
            )

        corroborating_closure_evidence = bool(
            corroborating_features
        )

        # --------------------------------------------------
        # NEW: Identify potentially correlated evidence
        # --------------------------------------------------

        blink_rate_elevated = (
            feature_evidence["blink_rate"] >= 1
        )

        perclos_elevated = (
            feature_evidence["perclos"] >= 1
        )

        correlated_evidence_present = (
            blink_rate_elevated
            and perclos_elevated
        )

        # --------------------------------------------------
        # NEW: Refined alert eligibility
        # --------------------------------------------------

        qualifies_for_alert = (
            len(high_groups) >= 2
            and corroborating_closure_evidence
        )

        self.latest_evidence = {

            "feature_evidence": feature_evidence,

            "group_evidence": group_evidence,

            "high_groups": high_groups,

            "elevated_groups": elevated_groups,

            "corroborating_closure_evidence":
                corroborating_closure_evidence,

            "corroborating_features":
                corroborating_features,

            "correlated_evidence_present":
                correlated_evidence_present,

            "qualifies_for_statistical_alert":
                qualifies_for_alert,

            "decision_engine_version":
                ENGINE_VERSION
        }

        # --------------------------------------------------
        # Persistence applies only to qualifying evidence
        # --------------------------------------------------

        if qualifies_for_alert:

            self.consecutive_high_updates += 1

        else:

            self.reset_persistence()

        # --------------------------------------------------
        # Final statistical decision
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


# ==========================================================
# 4. HELPER FUNCTIONS
# ==========================================================

def require(condition, message):

    if not condition:

        raise AssertionError(message)


def file_hash(path):

    sha = hashlib.sha256()

    with open(path, "rb") as file:

        for chunk in iter(
            lambda: file.read(65536), b""
        ):

            sha.update(chunk)

    return sha.hexdigest()


def normal_features(baseline):

    return {
        name: values["mean"]
        for name, values in baseline["statistics"].items()
    }


def compare(features, baseline):

    duration = baseline[
        "reference_duration_seconds"
    ]

    return compare_parameters(

        current_features=features,

        baseline=baseline,

        observation_duration_seconds=duration,

        valid_observation_seconds=duration,

        known_state_seconds=duration
    )


# ==========================================================
# 5. AUTOMATED TESTING
# ==========================================================

def run_tests(baseline):

    results = []

    normal = normal_features(baseline)

    normal_comparison = compare(normal, baseline)

    # Represents the unexpected alert pattern.

    correlated = normal.copy()

    correlated["blink_rate"] = 21.40

    correlated["perclos"] = 3.6825

    correlated_comparison = compare(
        correlated, baseline
    )

    # Represents corroborating closure-duration evidence.

    corroborated = correlated.copy()

    corroborated["closed_eye_time"] = 0.190

    corroborated["blink_duration"] = 0.250

    corroborated_comparison = compare(
        corroborated, baseline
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
    # TEST 1: Normal behaviour
    # ------------------------------------------------------

    def test_normal():

        engine = DecisionEngine()

        result = engine.update_statistics(
            normal_comparison, 300
        )

        require(
            result["status"] == "NORMAL",
            "Expected NORMAL."
        )

    execute("Normal baseline behaviour", test_normal)

    # ------------------------------------------------------
    # TEST 2: Increased blink rate alone
    # ------------------------------------------------------

    def test_blink_rate():

        features = normal.copy()

        features["blink_rate"] = 21.40

        engine = DecisionEngine()

        result = engine.update_statistics(
            compare(features, baseline), 300
        )

        require(
            result["status"] == "WARNING",
            "Expected WARNING."
        )

    execute("Increased blink rate alone", test_blink_rate)

    # ------------------------------------------------------
    # TEST 3: Increased PERCLOS alone
    # ------------------------------------------------------

    def test_perclos():

        features = normal.copy()

        features["perclos"] = 3.6825

        engine = DecisionEngine()

        result = engine.update_statistics(
            compare(features, baseline), 300
        )

        require(
            result["status"] == "WARNING",
            "Expected WARNING."
        )

    execute("Increased PERCLOS alone", test_perclos)

    # ------------------------------------------------------
    # TEST 4: Correlated evidence protection
    # ------------------------------------------------------

    def test_correlated_evidence():

        engine = DecisionEngine()

        for timestamp in [300, 305, 310, 315, 320, 325]:

            result = engine.update_statistics(
                correlated_comparison, timestamp
            )

            require(
                result["status"] == "WARNING",
                "Correlated evidence generated ALERT."
            )

            require(
                result["consecutive_high_updates"] == 0,
                "Nonqualifying evidence increased persistence."
            )

            require(
                not result["corroborating_closure_evidence"],
                "Unexpected closure corroboration."
            )

    execute(
        "Blink rate and PERCLOS double-counting protection",
        test_correlated_evidence
    )

    # ------------------------------------------------------
    # TEST 5: Original versus refined engine
    # ------------------------------------------------------

    def test_original_comparison():

        old_engine = OriginalDecisionEngine()

        new_engine = DecisionEngine()

        for timestamp in [300, 305, 310]:

            old_result = old_engine.update_statistics(
                correlated_comparison, timestamp
            )

            new_result = new_engine.update_statistics(
                correlated_comparison, timestamp
            )

        require(
            old_result["status"] == "ALERT",
            "Original alert pattern not reproduced."
        )

        require(
            new_result["status"] == "WARNING",
            "Refined engine did not prevent escalation."
        )

    execute(
        "Original versus refined decision comparison",
        test_original_comparison
    )

    # ------------------------------------------------------
    # TEST 6: Corroborated evidence first update
    # ------------------------------------------------------

    def test_first_update():

        engine = DecisionEngine()

        result = engine.update_statistics(
            corroborated_comparison, 300
        )

        require(
            result["status"] == "WARNING",
            "Alert generated before persistence."
        )

        require(
            result["consecutive_high_updates"] == 1,
            "Incorrect persistence count."
        )

    execute(
        "First corroborated statistical update",
        test_first_update
    )

    # ------------------------------------------------------
    # TEST 7: Persistent corroborated evidence
    # ------------------------------------------------------

    def test_persistent_alert():

        engine = DecisionEngine()

        for timestamp in [300, 305, 310]:

            result = engine.update_statistics(
                corroborated_comparison, timestamp
            )

        require(
            result["status"] == "ALERT",
            "Corroborated alert not generated."
        )

    execute(
        "Persistent corroborated statistical alert",
        test_persistent_alert
    )

    # ------------------------------------------------------
    # TEST 8: Long closure count corroboration
    # ------------------------------------------------------

    def test_long_closure_count():

        features = correlated.copy()

        features["long_closure_count"] = 2

        engine = DecisionEngine()

        for timestamp in [300, 305, 310]:

            result = engine.update_statistics(
                compare(features, baseline),
                timestamp
            )

        require(
            result["status"] == "ALERT",
            "Long closure corroboration failed."
        )

        require(
            "long_closure_count"
            in result["corroborating_features"],
            "Closure count evidence missing."
        )

    execute(
        "Long closure count corroboration",
        test_long_closure_count
    )

    # ------------------------------------------------------
    # TEST 9: Recovery
    # ------------------------------------------------------

    def test_recovery():

        engine = DecisionEngine()

        for timestamp in [300, 305, 310]:

            engine.update_statistics(
                corroborated_comparison, timestamp
            )

        result = engine.update_statistics(
            normal_comparison, 315
        )

        require(
            result["status"] == "NORMAL",
            "Recovery failed."
        )

        require(
            result["consecutive_high_updates"] == 0,
            "Persistence not reset."
        )

    execute("Recovery to normal behaviour", test_recovery)

    # ------------------------------------------------------
    # TEST 10: Loss of corroborating evidence
    # ------------------------------------------------------

    def test_corroboration_loss():

        engine = DecisionEngine()

        for timestamp in [300, 305, 310]:

            engine.update_statistics(
                corroborated_comparison, timestamp
            )

        result = engine.update_statistics(
            correlated_comparison, 315
        )

        require(
            result["status"] == "WARNING",
            "Alert remained without corroboration."
        )

        require(
            result["consecutive_high_updates"] == 0,
            "Persistence not reset."
        )

    execute(
        "Loss of corroborating evidence",
        test_corroboration_loss
    )

    # ------------------------------------------------------
    # TEST 11: Missing feature
    # ------------------------------------------------------

    def test_missing_feature():

        features = normal.copy()

        features["closed_eye_time"] = None

        engine = DecisionEngine()

        result = engine.update_statistics(
            compare(features, baseline), 300
        )

        require(
            result["status"] == "INSUFFICIENT_DATA",
            "Missing measurement treated as normal."
        )

    execute("Missing feature protection", test_missing_feature)

    # ------------------------------------------------------
    # TEST 12: Feature direction filtering
    # ------------------------------------------------------

    def test_direction():

        features = normal.copy()

        features["perclos"] = 0.1

        engine = DecisionEngine()

        result = engine.update_statistics(
            compare(features, baseline), 300
        )

        require(
            result["feature_evidence"]["perclos"] == 0,
            "Decrease counted as elevated evidence."
        )

    execute("Direction filtering", test_direction)

    # ------------------------------------------------------
    # TEST 13: Early statistical update
    # ------------------------------------------------------

    def test_early_update():

        engine = DecisionEngine()

        engine.update_statistics(
            corroborated_comparison, 300
        )

        result = engine.update_statistics(
            corroborated_comparison, 301
        )

        require(
            result["update_accepted"] is False,
            "Early update accepted."
        )

        require(
            result["consecutive_high_updates"] == 1,
            "Persistence increased too early."
        )

    execute("Early update protection", test_early_update)

    # ------------------------------------------------------
    # TEST 14: Missed statistical update
    # ------------------------------------------------------

    def test_missed_update():

        engine = DecisionEngine()

        engine.update_statistics(
            corroborated_comparison, 300
        )

        engine.update_statistics(
            corroborated_comparison, 305
        )

        result = engine.update_statistics(
            corroborated_comparison, 320
        )

        require(
            result["consecutive_high_updates"] == 1,
            "Missed update did not reset persistence."
        )

    execute("Missed update protection", test_missed_update)

    # ------------------------------------------------------
    # TEST 15: Stale statistical result
    # ------------------------------------------------------

    def test_stale_result():

        engine = DecisionEngine()

        engine.update_statistics(
            normal_comparison, 300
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
            "Stale result remained active."
        )

    execute("Stale decision protection", test_stale_result)

    # ------------------------------------------------------
    # TEST 16: Short blink
    # ------------------------------------------------------

    def test_short_blink():

        monitor = ContinuousClosureMonitor(
            closed_threshold, max_gap
        )

        for i in range(4):

            result = monitor.update(i / 10, low_ear)

        require(
            result["status"] == "CLOSURE_IN_PROGRESS",
            "Short blink generated closure warning."
        )

        result = monitor.update(0.4, high_ear)

        require(
            result["closure_duration_seconds"] == 0,
            "Closure timer did not reset."
        )

    execute("Short blink protection", test_short_blink)

    # ------------------------------------------------------
    # TEST 17: Continuous closure warning
    # ------------------------------------------------------

    def test_closure_warning():

        monitor = ContinuousClosureMonitor(
            closed_threshold, max_gap
        )

        for i in range(13):

            result = monitor.update(i / 10, low_ear)

        require(
            result["status"] == "CLOSURE_WARNING",
            "Closure warning failed."
        )

    execute(
        "Continuous closure warning",
        test_closure_warning
    )

    # ------------------------------------------------------
    # TEST 18: Immediate closure alert during warm-up
    # ------------------------------------------------------

    def test_immediate_alert():

        monitor = ContinuousClosureMonitor(
            closed_threshold, max_gap
        )

        engine = DecisionEngine()

        for i in range(23):

            closure = monitor.update(i / 10, low_ear)

        result = engine.final_decision(
            closure, 2.2
        )

        require(
            result["final_status"] == "ALERT",
            "Warm-up blocked immediate closure alert."
        )

        require(
            result["reason"] == "SUSTAINED_EYE_CLOSURE",
            "Incorrect alert reason."
        )

    execute(
        "Immediate closure alert during warm-up",
        test_immediate_alert
    )

    # ------------------------------------------------------
    # TEST 19: Missing EAR
    # ------------------------------------------------------

    def test_missing_ear():

        monitor = ContinuousClosureMonitor(
            closed_threshold, max_gap
        )

        monitor.update(0, low_ear)

        result = monitor.update(
            0.1, None, False
        )

        require(
            result["status"] == "INSUFFICIENT_DATA",
            "Missing EAR accepted."
        )

        require(
            monitor.closure_start is None,
            "Closure timer not reset."
        )

    execute("Missing EAR protection", test_missing_ear)

    # ------------------------------------------------------
    # TEST 20: Frame gap
    # ------------------------------------------------------

    def test_frame_gap():

        monitor = ContinuousClosureMonitor(
            closed_threshold, max_gap
        )

        monitor.update(0, low_ear)

        result = monitor.update(3.0, low_ear)

        require(
            result["status"] == "INSUFFICIENT_DATA",
            "Missing interval counted as closure."
        )

    execute("Frame-gap protection", test_frame_gap)

    return results


# ==========================================================
# 6. LOCATE COMPARISON IN SAVED STATISTICAL RECORD
# ==========================================================

def find_comparison(data):

    if isinstance(data, dict):

        if (
            "comparison_status" in data
            and "feature_results" in data
        ):

            return data

        for value in data.values():

            result = find_comparison(value)

            if result is not None:

                return result

    elif isinstance(data, list):

        for value in data:

            result = find_comparison(value)

            if result is not None:

                return result

    return None


def find_timestamp(record):

    possible_keys = [

        "timestamp_seconds",
        "timestamp",
        "elapsed_seconds",
        "elapsed_time",
        "update_timestamp",
        "window_end_seconds",
        "window_end"
    ]

    for key in possible_keys:

        value = record.get(key)

        if (
            isinstance(value, (int, float))
            and not isinstance(value, bool)
            and math.isfinite(value)
        ):

            return float(value)

    return None


# ==========================================================
# 7. REPLAY ACTUAL UNEXPECTED ALERT SESSION
# ==========================================================

def replay_previous_session():

    filename = (
        f"live_monitoring_statistics_"
        f"{REPLAY_SESSION_ID}.jsonl"
    )

    candidates = [

        RESULTS / filename,

        PROJECT / "logs" / filename
    ]

    path = next(
        (p for p in candidates if p.exists()),
        None
    )

    if path is None:

        raise FileNotFoundError(
            f"Statistical replay file not found: {filename}"
        )

    original_engine = OriginalDecisionEngine()

    refined_engine = DecisionEngine()

    replay_results = []

    source_hash_before = file_hash(path)

    print("\n" + "=" * 65)

    print("ACTUAL SESSION REPLAY")

    print("=" * 65)

    print("Session:", REPLAY_SESSION_ID)

    print("Participant condition: Reported alert")

    print("Source:", path)

    print()

    print(
        f"{'Time':<12}"
        f"{'Original':<15}"
        f"{'Refined':<15}"
        f"{'Corroboration'}"
    )

    with open(path, "r", encoding="utf-8-sig") as file:

        for line in file:

            if not line.strip():

                continue

            record = json.loads(line)

            comparison = find_comparison(record)

            if comparison is None:

                continue

            timestamp = find_timestamp(record)

            if timestamp is None:

                raise ValueError(
                    "Could not identify recorded update timestamp. "
                    "Inspect the statistical JSONL structure."
                )

            original_result = (
                original_engine.update_statistics(
                    comparison, timestamp
                )
            )

            refined_result = (
                refined_engine.update_statistics(
                    comparison, timestamp
                )
            )

            corroboration = refined_result.get(
                "corroborating_closure_evidence",
                False
            )

            replay_results.append({

                "timestamp_seconds": timestamp,

                "original_status":
                    original_result["status"],

                "refined_status":
                    refined_result["status"],

                "corroborating_closure_evidence":
                    corroboration,

                "original_result":
                    original_result,

                "refined_result":
                    refined_result
            })

            print(
                f"{timestamp:<12.2f}"
                f"{original_result['status']:<15}"
                f"{refined_result['status']:<15}"
                f"{corroboration}"
            )

    require(
        len(replay_results) == 6,
        "Expected six recorded statistical updates."
    )

    original_alerts = sum(
        item["original_status"] == "ALERT"
        for item in replay_results
    )

    refined_alerts = sum(
        item["refined_status"] == "ALERT"
        for item in replay_results
    )

    refined_warnings = sum(
        item["refined_status"] == "WARNING"
        for item in replay_results
    )

    require(
        original_alerts == 4,
        "Original alert pattern was not reproduced."
    )

    require(
        refined_alerts == 0,
        "Unexpected statistical alert remains."
    )

    require(
        refined_warnings == 6,
        "Expected deviations to remain visible as warnings."
    )

    source_unchanged = (
        file_hash(path) == source_hash_before
    )

    require(
        source_unchanged,
        "Original statistical recording changed."
    )

    print("\n--- REPLAY SUMMARY ---")

    print("Statistical updates:", len(replay_results))

    print("Original ALERT updates:", original_alerts)

    print("Refined ALERT updates:", refined_alerts)

    print("Refined WARNING updates:", refined_warnings)

    print("Original recording unchanged:", source_unchanged)

    print("[PASS] Historical alert regression test")

    return {

        "session_id": REPLAY_SESSION_ID,

        "source_file": str(path),

        "source_sha256": source_hash_before,

        "source_unchanged": source_unchanged,

        "participant_reported_alert": True,

        "statistical_updates": len(replay_results),

        "original_alert_updates": original_alerts,

        "refined_alert_updates": refined_alerts,

        "refined_warning_updates": refined_warnings,

        "replay_results": replay_results,

        "passed": True
    }


# ==========================================================
# 8. MAIN PROGRAM
# ==========================================================

def main():

    print("=" * 65)

    print("REFINED MULTI-PARAMETER DECISION ENGINE")

    print("=" * 65)

    print("Participant:", PARTICIPANT_ID)

    print("Engine version:", ENGINE_VERSION)

    print("Mode: OFFLINE TESTING AND SESSION REPLAY")

    print("Webcam required: No")

    baseline = load_personalized_baseline(
        PARTICIPANT_ID,
        verbose=False
    )

    print("\n[PASS] Personalized baseline loaded.")

    baseline_path = Path(
        baseline["baseline_path"]
    )

    profile_path = (
        PROJECT
        / "baseline"
        / "profiles"
        / PARTICIPANT_ID
        / "profile.json"
    )

    baseline_hash_before = file_hash(baseline_path)

    profile_hash_before = file_hash(profile_path)

    original_engine_path = Path(original.__file__)

    original_hash_before = file_hash(
        original_engine_path
    )

    print("\n--- REFINED DECISION CONFIGURATION ---")

    print("Evidence groups:", len(EVIDENCE_GROUPS))

    print("Update interval:", UPDATE_INTERVAL)

    print(
        "Required persistent updates:",
        REQUIRED_PERSISTENT_UPDATES
    )

    print(
        "Corroborating closure evidence required: Yes"
    )

    print(
        "Independent closure monitor retained: Yes"
    )

    print("\n--- AUTOMATED TESTS ---")

    test_results = run_tests(baseline)

    passed = sum(
        result["passed"]
        for result in test_results
    )

    total = len(test_results)

    failed = total - passed

    # ------------------------------------------------------
    # Actual session replay
    # ------------------------------------------------------

    try:

        replay_report = replay_previous_session()

    except Exception as error:

        print("\n[FAIL] Historical session replay:", error)

        replay_report = {
            "passed": False,
            "error": str(error)
        }

    # ------------------------------------------------------
    # Verify original file integrity
    # ------------------------------------------------------

    baseline_unchanged = (
        file_hash(baseline_path)
        == baseline_hash_before
    )

    profile_unchanged = (
        file_hash(profile_path)
        == profile_hash_before
    )

    original_engine_unchanged = (
        file_hash(original_engine_path)
        == original_hash_before
    )

    all_passed = (

        failed == 0

        and replay_report["passed"]

        and baseline_unchanged

        and profile_unchanged

        and original_engine_unchanged
    )

    # ------------------------------------------------------
    # Save verification report
    # ------------------------------------------------------

    RESULTS.mkdir(
        parents=True,
        exist_ok=True
    )

    timestamp = datetime.now().strftime(
        "%Y%m%d_%H%M%S_%f"
    )

    report_path = (

        RESULTS

        / f"refined_decision_engine_tests_"
          f"{PARTICIPANT_ID}_{timestamp}.json"
    )

    report = {

        "participant_id": PARTICIPANT_ID,

        "engine_version": ENGINE_VERSION,

        "created_at": datetime.now().isoformat(),

        "baseline_sha256": baseline_hash_before,

        "original_engine_sha256":
            original_hash_before,

        "total_tests": total,

        "passed_tests": passed,

        "failed_tests": failed,

        "test_results": test_results,

        "historical_session_replay":
            replay_report,

        "baseline_unchanged":
            baseline_unchanged,

        "profile_unchanged":
            profile_unchanged,

        "original_engine_unchanged":
            original_engine_unchanged,

        "all_checks_passed": all_passed,

        "fresh_recording_validation": False,

        "decision_thresholds_validated": False,

        "clinical_validation": False,

        "driving_validation": False
    }

    with open(
        report_path, "w", encoding="utf-8"
    ) as file:

        json.dump(
            report,
            file,
            indent=4,
            allow_nan=False
        )

    # ------------------------------------------------------
    # Final summary
    # ------------------------------------------------------

    print("\n" + "=" * 65)

    print("REFINED DECISION ENGINE TEST SUMMARY")

    print("=" * 65)

    print("Automated tests:", total)

    print("Passed tests:", passed)

    print("Failed tests:", failed)

    print(
        f"Pass percentage: {passed / total * 100:.2f}%"
    )

    print(
        "Historical replay passed:",
        replay_report["passed"]
    )

    print("Baseline unchanged:", baseline_unchanged)

    print("Profile unchanged:", profile_unchanged)

    print(
        "Original engine unchanged:",
        original_engine_unchanged
    )

    print("Fresh recording validation: Pending")

    print("Audible alert implemented: No")

    print("Actual drowsiness validated: No")

    print("\nReport saved:", report_path)

    if all_passed:

        print(
            "\nALL REFINED DECISION ENGINE CHECKS PASSED"
        )

        print(
            "\nNEXT STEP: Integrate refined engine "
            "and validate on a fresh recording."
        )

    else:

        print("\nREFINED ENGINE VERIFICATION INCOMPLETE")

        raise SystemExit(1)


if __name__ == "__main__":

    main()

#python -m py_compile src/44_refined_decision_engine.py
#python src/44_refined_decision_engine.py