
import argparse
import hashlib
import importlib
import json
import math

from contextlib import contextmanager
from datetime import datetime
from pathlib import Path


# ==========================================================
# 1. PROJECT CONFIGURATION
# ==========================================================

PROJECT = Path(__file__).resolve().parents[1]

PARTICIPANT_ID = "P001"

SYSTEM_VERSION = "3.0"

LOGS = PROJECT / "logs" / "Final_V3"

RESULTS = PROJECT / "results" / "Final_V3"

RECENT_WINDOW_SECONDS = 15.0

KNOWN_STATES = {
    "OPEN",
    "CLOSING",
    "CLOSED",
    "REOPENING"
}


# ==========================================================
# 2. IMPORT VERIFIED COMPONENTS
# ==========================================================

observation_module = importlib.import_module(
    "41_observation_window"
)

monitoring = importlib.import_module(
    "43_realtime_personalized_monitoring"
)

audio_integration = importlib.import_module(
    "49_realtime_audio_integration"
)

final_v2 = importlib.import_module(
    "55_refined_realtime_audio_monitoring"
)

recovery_engine = importlib.import_module(
    "57_recovery_aware_decision_engine"
)

baseline_loader = importlib.import_module(
    "54_refined_baseline_loading"
)

BaseObservationWindow = (
    observation_module.ObservationWindow
)

BaseDecisionEngine = (
    recovery_engine.DecisionEngine
)


# ==========================================================
# 3. RUNTIME CONNECTION STATE
# ==========================================================

ACTIVE_WINDOW = None

ACTIVE_BASELINE = None


# ==========================================================
# 4. FILE INTEGRITY
# ==========================================================

def file_hash(path):

    return hashlib.sha256(
        Path(path).read_bytes()
    ).hexdigest()


def require(condition, message):

    if not condition:

        raise AssertionError(message)


# ==========================================================
# 5. RECENT MEASUREMENT COVERAGE
# ==========================================================

def calculate_recent_coverage(
    frames,
    timestamp,
    max_frame_gap,
    window_seconds=RECENT_WINDOW_SECONDS
):

    timestamp = float(timestamp)

    window_seconds = float(window_seconds)

    window_start = timestamp - window_seconds

    valid_seconds = 0.0

    known_seconds = 0.0

    previous = None

    for current in frames:

        if previous is None:

            previous = current

            continue

        t1 = float(previous["timestamp"])

        t2 = float(current["timestamp"])

        gap = t2 - t1

        if t2 > timestamp:

            break

        if t2 <= window_start:

            previous = current

            continue

        if (
            gap <= 0
            or gap > max_frame_gap
        ):

            previous = current

            continue

        interval_start = max(
            t1,
            window_start
        )

        interval_end = min(
            t2,
            timestamp
        )

        interval = max(
            0.0,
            interval_end - interval_start
        )

        if (
            previous["valid"]
            and current["valid"]
        ):

            valid_seconds += interval

            if previous["state"] in KNOWN_STATES:

                known_seconds += interval

        previous = current

    valid_coverage = min(
        100.0,
        valid_seconds / window_seconds * 100.0
    )

    known_coverage = min(
        100.0,
        known_seconds / window_seconds * 100.0
    )

    effective_coverage = min(
        valid_coverage,
        known_coverage
    )

    return {

        "window_seconds": window_seconds,

        "valid_observation_seconds":
            valid_seconds,

        "known_state_seconds":
            known_seconds,

        "valid_coverage_percent":
            valid_coverage,

        "known_state_coverage_percent":
            known_coverage,

        "effective_coverage_percent":
            effective_coverage

    }


# ==========================================================
# 6. OBSERVATION WINDOW ADAPTER
# ==========================================================

class RecoveryObservationWindow(
    BaseObservationWindow
):

    def __init__(self, *args, **kwargs):

        global ACTIVE_WINDOW

        super().__init__(*args, **kwargs)

        ACTIVE_WINDOW = self

    def get_recent_evidence(
        self,
        timestamp,
        baseline_statistics
    ):

        coverage = calculate_recent_coverage(

            frames=self.frames,

            timestamp=timestamp,

            max_frame_gap=self.max_frame_gap

        )

        evidence = (
            recovery_engine.calculate_recent_evidence(

                events=self.events,

                timestamp=timestamp,

                recent_coverage_percent=(
                    coverage[
                        "effective_coverage_percent"
                    ]
                ),

                baseline_statistics=(
                    baseline_statistics
                ),

                window_seconds=(
                    RECENT_WINDOW_SECONDS
                )

            )
        )

        evidence["coverage_details"] = coverage

        return evidence


# ==========================================================
# 7. RECOVERY-AWARE AUDIO DECISION ENGINE
# ==========================================================

class RecoveryAudioDecisionEngine(
    BaseDecisionEngine
):

    def update_statistics(
        self,
        comparison,
        timestamp,
        recent_evidence=None
    ):

        if recent_evidence is None:

            require(
                ACTIVE_WINDOW is not None,
                "Active observation window missing."
            )

            require(
                ACTIVE_BASELINE is not None,
                "Active personalized baseline missing."
            )

            require(
                ACTIVE_WINDOW.latest_timestamp
                == timestamp,
                "Live timestamp synchronization failed."
            )

            recent_evidence = (
                ACTIVE_WINDOW.get_recent_evidence(

                    timestamp,

                    ACTIVE_BASELINE["statistics"]

                )
            )

        result = super().update_statistics(

            comparison,

            timestamp,

            recent_evidence

        )

        return result

    def final_decision(
        self,
        closure_result,
        current_timestamp
    ):

        decision = super().final_decision(

            closure_result,

            current_timestamp

        )

        controller = (
            audio_integration.ACTIVE_AUDIO_CONTROLLER
        )

        if controller is not None:

            controller.update(
                decision["final_status"]
            )

        return decision


# ==========================================================
# 8. RUNTIME CONFIGURATION
# ==========================================================

@contextmanager
def configure_v3_runtime(baseline):

    global ACTIVE_BASELINE
    global ACTIVE_WINDOW

    previous_baseline = ACTIVE_BASELINE

    previous_window = ACTIVE_WINDOW

    ACTIVE_BASELINE = baseline

    ACTIVE_WINDOW = None

    try:

        with final_v2.configure_final_runtime():

            # Verify existing V2 components before
            # replacing the decision connection.

            final_v2.verify_runtime(baseline)

            monitoring_changes = {

                "ObservationWindow":
                    RecoveryObservationWindow,

                "DecisionEngine":
                    RecoveryAudioDecisionEngine,

                "LOGS": LOGS,

                "RESULTS": RESULTS,

                "WINDOW_NAME":
                    "Recovery-Aware Monitoring V3"

            }

            audio_changes = {

                "AudioEnabledDecisionEngine":
                    RecoveryAudioDecisionEngine,

                "AUDIO_LOGS": LOGS,

                "AUDIO_RESULTS": RESULTS

            }

            saved_monitoring = {

                name: getattr(monitoring, name)

                for name in monitoring_changes

            }

            saved_audio = {

                name: getattr(audio_integration, name)

                for name in audio_changes

            }

            try:

                for name, value in (
                    monitoring_changes.items()
                ):

                    setattr(
                        monitoring,
                        name,
                        value
                    )

                for name, value in (
                    audio_changes.items()
                ):

                    setattr(
                        audio_integration,
                        name,
                        value
                    )

                yield

            finally:

                for name, value in (
                    saved_monitoring.items()
                ):

                    setattr(
                        monitoring,
                        name,
                        value
                    )

                for name, value in (
                    saved_audio.items()
                ):

                    setattr(
                        audio_integration,
                        name,
                        value
                    )

    finally:

        ACTIVE_BASELINE = previous_baseline

        ACTIVE_WINDOW = previous_window


# ==========================================================
# 9. SYNTHETIC FRAME GENERATION
# ==========================================================

def create_test_window(
    missing_measurements=False,
    unknown_states=False
):

    window = RecoveryObservationWindow(

        duration=300.0,

        max_frame_gap=0.2,

        minimum_coverage=90.0

    )

    for index in range(301):

        timestamp = index / 10.0

        valid = True

        state = "OPEN"

        if 20.0 <= timestamp <= 23.0:

            if missing_measurements:

                valid = False

            if unknown_states:

                state = "UNKNOWN"

        window.add_frame(

            timestamp=timestamp,

            valid_measurement=valid,

            state=state

        )

    return window


# ==========================================================
# 10. SYNTHETIC EVENT GENERATION
# ==========================================================

def create_test_event(
    start_time,
    closed_duration
):

    closed_start = start_time + 0.1

    reopening_start = (
        closed_start + closed_duration
    )

    end_time = reopening_start + 0.1

    return {

        "start_time": start_time,

        "closed_start": closed_start,

        "reopening_start": reopening_start,

        "end_time": end_time,

        "closing_time":
            closed_start - start_time,

        "closed_eye_time":
            reopening_start - closed_start,

        "reopening_time":
            end_time - reopening_start,

        "blink_duration":
            end_time - start_time

    }


# ==========================================================
# 11. MOCK AUDIO CONTROLLER
# ==========================================================

class MockAudioController:

    def __init__(self):

        self.statuses = []

    def update(self, status):

        self.statuses.append(status)


# ==========================================================
# 12. PREFLIGHT VERIFICATION
# ==========================================================

def run_preflight(baseline):

    checks = []

    def execute(name, function):

        try:

            function()

            passed = True

            error = None

        except Exception as exc:

            passed = False

            error = str(exc)

        checks.append({

            "name": name,

            "passed": passed,

            "error": error

        })

        print(
            f"[{'PASS' if passed else 'FAIL'}] "
            f"{name}"
        )

        if error:

            print("       ", error)

    # ------------------------------------------------------
    # Test 1: Correct observation window
    # ------------------------------------------------------

    def test_window_connection():

        require(

            monitoring.ObservationWindow
            is RecoveryObservationWindow,

            "Incorrect observation window."

        )

    execute(
        "Recovery observation window connected",
        test_window_connection
    )

    # ------------------------------------------------------
    # Test 2: Correct decision engine
    # ------------------------------------------------------

    def test_engine_connection():

        require(

            monitoring.DecisionEngine
            is RecoveryAudioDecisionEngine,

            "Incorrect decision engine."

        )

    execute(
        "Recovery-aware decision engine connected",
        test_engine_connection
    )

    # ------------------------------------------------------
    # Test 3: Audio compatibility
    # ------------------------------------------------------

    def test_audio_connection():

        require(

            audio_integration.AudioEnabledDecisionEngine
            is RecoveryAudioDecisionEngine,

            "Incorrect audio engine."

        )

    execute(
        "Audio integration connected to V3",
        test_audio_connection
    )

    # ------------------------------------------------------
    # Test 4: Complete coverage
    # ------------------------------------------------------

    def test_complete_coverage():

        window = create_test_window()

        evidence = window.get_recent_evidence(

            30.0,

            baseline["statistics"]

        )

        require(

            math.isclose(

                evidence["recent_coverage_percent"],

                100.0,

                abs_tol=0.00001

            ),

            "Complete coverage not reproduced."

        )

    execute(
        "Complete recent measurement coverage",
        test_complete_coverage
    )

    # ------------------------------------------------------
    # Test 5: Missing measurements
    # ------------------------------------------------------

    def test_missing_measurements():

        window = create_test_window(

            missing_measurements=True

        )

        evidence = window.get_recent_evidence(

            30.0,

            baseline["statistics"]

        )

        require(

            evidence["recent_coverage_percent"] < 90,

            "Missing measurements not excluded."

        )

        require(

            not evidence["recent_quality_sufficient"],

            "Low-quality evidence accepted."

        )

    execute(
        "Missing measurement protection",
        test_missing_measurements
    )

    # ------------------------------------------------------
    # Test 6: Unknown eye states
    # ------------------------------------------------------

    def test_unknown_states():

        window = create_test_window(

            unknown_states=True

        )

        evidence = window.get_recent_evidence(

            30.0,

            baseline["statistics"]

        )

        require(

            evidence["recent_coverage_percent"] < 90,

            "Unknown eye states not excluded."

        )

    execute(
        "Unknown eye-state protection",
        test_unknown_states
    )

    # ------------------------------------------------------
    # Test 7: One prolonged closure
    # ------------------------------------------------------

    def test_single_closure():

        window = create_test_window()

        window.add_event(

            create_test_event(20.0, 2.0)

        )

        evidence = window.get_recent_evidence(

            30.0,

            baseline["statistics"]

        )

        require(

            evidence[
                "recent_prolonged_closure_count"
            ] == 1,

            "Single closure count incorrect."

        )

        require(

            not evidence[
                "repeated_closure_evidence"
            ],

            "Single closure treated as repeated."

        )

    execute(
        "Single prolonged closure protection",
        test_single_closure
    )

    # ------------------------------------------------------
    # Test 8: Repeated prolonged closures
    # ------------------------------------------------------

    def test_repeated_closures():

        window = create_test_window()

        window.add_event(

            create_test_event(17.0, 2.0)

        )

        window.add_event(

            create_test_event(24.0, 2.0)

        )

        evidence = window.get_recent_evidence(

            30.0,

            baseline["statistics"]

        )

        require(

            evidence[
                "recent_prolonged_closure_count"
            ] == 2,

            "Repeated closure count incorrect."

        )

        require(

            evidence[
                "repeated_closure_evidence"
            ],

            "Repeated closure evidence missing."

        )

    execute(
        "Repeated prolonged closure evidence",
        test_repeated_closures
    )

    # ------------------------------------------------------
    # Test 9: Expired event
    # ------------------------------------------------------

    def test_expired_event():

        window = create_test_window()

        window.add_event(

            create_test_event(5.0, 2.0)

        )

        evidence = window.get_recent_evidence(

            30.0,

            baseline["statistics"]

        )

        require(

            evidence[
                "recent_prolonged_closure_count"
            ] == 0,

            "Expired event retained."

        )

    execute(
        "Recent event expiration",
        test_expired_event
    )

    # ------------------------------------------------------
    # Test 10: Recent blink timing evidence
    # ------------------------------------------------------

    def test_recent_timing():

        window = create_test_window()

        window.add_event(

            create_test_event(20.0, 0.3)

        )

        window.add_event(

            create_test_event(24.0, 0.3)

        )

        evidence = window.get_recent_evidence(

            30.0,

            baseline["statistics"]

        )

        require(

            evidence["recent_short_blink_count"] == 2,

            "Recent short blink count incorrect."

        )

        require(

            evidence["recent_timing_evidence"],

            "Abnormal timing evidence not detected."

        )

    execute(
        "Recent blink timing calculation",
        test_recent_timing
    )

    # ------------------------------------------------------
    # Test 11: Automatic evidence connection
    # ------------------------------------------------------

    def test_automatic_connection():

        create_test_window()

        engine = RecoveryAudioDecisionEngine()

        result = engine.update_statistics(

            {
                "comparison_status":
                    "WINDOW_WARMING_UP",

                "feature_results": {}
            },

            30.0

        )

        require(

            result["recent_evidence"] is not None,

            "Recent evidence not supplied."

        )

        require(

            result["recent_evidence"][
                "timestamp_seconds"
            ] == 30.0,

            "Incorrect recent evidence timestamp."

        )

    execute(
        "Automatic recent evidence connection",
        test_automatic_connection
    )

    # ------------------------------------------------------
    # Test 12: Timestamp mismatch protection
    # ------------------------------------------------------

    def test_timestamp_protection():

        create_test_window()

        engine = RecoveryAudioDecisionEngine()

        rejected = False

        try:

            engine.update_statistics(

                {
                    "comparison_status":
                        "WINDOW_WARMING_UP",

                    "feature_results": {}
                },

                29.9

            )

        except AssertionError:

            rejected = True

        require(

            rejected,

            "Mismatched timestamp accepted."

        )

    execute(
        "Timestamp synchronization protection",
        test_timestamp_protection
    )

    # ------------------------------------------------------
    # Test 13: Immediate audio alert
    # ------------------------------------------------------

    def test_immediate_audio():

        original_controller = (
            audio_integration.ACTIVE_AUDIO_CONTROLLER
        )

        mock = MockAudioController()

        try:

            audio_integration.ACTIVE_AUDIO_CONTROLLER = (
                mock
            )

            engine = RecoveryAudioDecisionEngine()

            decision = engine.final_decision(

                {
                    "status": "CLOSURE_ALERT",

                    "closure_duration_seconds": 2.5
                },

                10.0

            )

            require(

                decision["final_status"] == "ALERT",

                "Immediate alert blocked."

            )

            require(

                mock.statuses == ["ALERT"],

                "Alert not delivered to audio controller."

            )

        finally:

            audio_integration.ACTIVE_AUDIO_CONTROLLER = (
                original_controller
            )

    execute(
        "Immediate closure alert reaches audio",
        test_immediate_audio
    )

    # ------------------------------------------------------
    # Test 14: Audio recovery
    # ------------------------------------------------------

    def test_audio_recovery():

        original_controller = (
            audio_integration.ACTIVE_AUDIO_CONTROLLER
        )

        mock = MockAudioController()

        try:

            audio_integration.ACTIVE_AUDIO_CONTROLLER = (
                mock
            )

            engine = RecoveryAudioDecisionEngine()

            engine.final_decision(

                {
                    "status": "CLOSURE_ALERT",

                    "closure_duration_seconds": 2.5
                },

                10.0

            )

            engine.final_decision(

                {
                    "status": "NO_SUSTAINED_CLOSURE",

                    "closure_duration_seconds": 0.0
                },

                10.1

            )

            require(

                mock.statuses == [
                    "ALERT",
                    "WARMING_UP"
                ],

                "Audio recovery signal missing."

            )

        finally:

            audio_integration.ACTIVE_AUDIO_CONTROLLER = (
                original_controller
            )

    execute(
        "Audio recovery signal",
        test_audio_recovery
    )

    # ------------------------------------------------------
    # Test 15: Invalid measurement
    # ------------------------------------------------------

    def test_invalid_measurement():

        engine = RecoveryAudioDecisionEngine()

        decision = engine.final_decision(

            {
                "status": "INSUFFICIENT_DATA",

                "closure_duration_seconds": 0.0
            },

            10.0

        )

        require(

            decision["final_status"]
            == "INSUFFICIENT_DATA",

            "Invalid measurement accepted."

        )

    execute(
        "Invalid measurement protection",
        test_invalid_measurement
    )

    # ------------------------------------------------------
    # Test 16: Baseline compatibility
    # ------------------------------------------------------

    def test_baseline():

        require(

            baseline["baseline"]["baseline_version"]
            == "2.0",

            "Incorrect baseline version."

        )

        require(

            baseline["participant_id"]
            == PARTICIPANT_ID,

            "Incorrect participant."

        )

        require(

            len(baseline["statistics"]) == 8,

            "Incorrect feature count."

        )

    execute(
        "Personalized baseline V2 compatibility",
        test_baseline
    )

    # ------------------------------------------------------
    # Test 17: Separate output directories
    # ------------------------------------------------------

    def test_directories():

        require(

            monitoring.LOGS
            == audio_integration.AUDIO_LOGS
            == LOGS,

            "Log directory mismatch."

        )

        require(

            monitoring.RESULTS
            == audio_integration.AUDIO_RESULTS
            == RESULTS,

            "Results directory mismatch."

        )

    execute(
        "Separate Final_V3 output directories",
        test_directories
    )

    return checks


# ==========================================================
# 13. MAIN PROGRAM
# ==========================================================

def main():

    print("=" * 75)

    print(
        "STAGE 18.7.5 - "
        "RECOVERY-AWARE RUNTIME INTEGRATION"
    )

    print("=" * 75)

    print("Participant:", PARTICIPANT_ID)

    print("System version:", SYSTEM_VERSION)

    print("Decision engine: V3")

    print("Historical window: 300 seconds")

    print("Recent evidence window: 15 seconds")

    print("Mode: PREFLIGHT")

    print("Webcam required: No")

    print("Physical audio playback: No")

    baseline = (
        baseline_loader.load_personalized_baseline(

            PARTICIPANT_ID,

            verbose=False

        )
    )

    baseline_path = Path(
        baseline["baseline_path"]
    )

    profile_path = (
        baseline_path.parent / "profile.json"
    )

    protected_files = [

        baseline_path,

        profile_path,

        Path(monitoring.__file__),

        Path(audio_integration.__file__),

        Path(final_v2.__file__),

        Path(recovery_engine.__file__),

        Path(observation_module.__file__),

        Path(baseline_loader.__file__)

    ]

    protected_hashes = {

        str(path): file_hash(path)

        for path in protected_files

    }

    original_engine = monitoring.DecisionEngine

    original_window = monitoring.ObservationWindow

    original_audio_engine = (
        audio_integration.AudioEnabledDecisionEngine
    )

    print("\n--- EXISTING RUNTIME VERIFICATION ---")

    with configure_v3_runtime(baseline):

        print("\n--- V3 INTEGRATION TESTS ---")

        checks = run_preflight(baseline)

    # Confirm original module references restored.

    restored = (

        monitoring.DecisionEngine
        is original_engine

        and monitoring.ObservationWindow
        is original_window

        and audio_integration.AudioEnabledDecisionEngine
        is original_audio_engine

    )

    checks.append({

        "name": "Original runtime references restored",

        "passed": restored,

        "error": None

    })

    print(

        f"[{'PASS' if restored else 'FAIL'}] "
        "Original runtime references restored"

    )

    protected_unchanged = all(

        file_hash(path) == expected_hash

        for path, expected_hash
        in protected_hashes.items()

    )

    checks.append({

        "name": "Protected files unchanged",

        "passed": protected_unchanged,

        "error": None

    })

    print(

        f"[{'PASS' if protected_unchanged else 'FAIL'}] "
        "Protected files unchanged"

    )

    passed = sum(

        item["passed"]

        for item in checks

    )

    total = len(checks)

    all_passed = passed == total

    RESULTS.mkdir(

        parents=True,

        exist_ok=True

    )

    LOGS.mkdir(

        parents=True,

        exist_ok=True

    )

    timestamp = datetime.now().strftime(
        "%Y%m%d_%H%M%S_%f"
    )

    report_path = (

        RESULTS

        / f"runtime_integration_preflight_"
          f"{PARTICIPANT_ID}_{timestamp}.json"

    )

    report = {

        "participant_id": PARTICIPANT_ID,

        "system_version": SYSTEM_VERSION,

        "baseline_version": "2.0",

        "decision_engine_version": "3.0",

        "historical_window_seconds": 300,

        "recent_window_seconds": 15,

        "total_checks": total,

        "passed_checks": passed,

        "failed_checks": total - passed,

        "checks": checks,

        "protected_files_unchanged":
            protected_unchanged,

        "original_runtime_restored":
            restored,

        "runtime_preflight_passed":
            all_passed,

        "live_runtime_verified": False,

        "physical_audio_verified": False,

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

    print("\n" + "=" * 75)

    print("V3 RUNTIME INTEGRATION SUMMARY")

    print("=" * 75)

    print("Total integration checks:", total)

    print("Passed checks:", passed)

    print("Failed checks:", total - passed)

    print("Protected files unchanged:",
          protected_unchanged)

    print("Original runtime restored:",
          restored)

    print("Live runtime verified: False")

    print("Physical audio verified: False")

    print("\nReport saved:")

    print(report_path)

    if not all_passed:

        raise SystemExit(

            "V3 RUNTIME PREFLIGHT FAILED"

        )

    print("\nV3 RUNTIME PREFLIGHT PASSED")

    print(
        "NEXT STEP: Complete live runtime "
        "connection and verification."
    )


if __name__ == "__main__":

    main()
#python src/61_recovery_aware_runtime_integration.py