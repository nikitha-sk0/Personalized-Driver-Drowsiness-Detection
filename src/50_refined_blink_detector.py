import importlib
import json
from pathlib import Path
from datetime import datetime

# ==========================================
# 1. IMPORT EXISTING DETECTOR
# ==========================================

original = importlib.import_module(
    "33_corrected_blink_detector"
)

BaseBlinkDetector = original.BlinkDetector

DETECTOR_VERSION = "2.0"


# ==========================================
# 2. REFINED BLINK DETECTOR
# ==========================================

class BlinkDetector(BaseBlinkDetector):

    def __init__(
        self,
        open_threshold,
        closed_threshold,
        max_frame_gap=0.20,
        max_transition_time=0.50
    ):

        super().__init__(
            open_threshold,
            closed_threshold,
            max_frame_gap,
            max_transition_time
        )

        self.recovered_reopenings = 0

    def update(self, ear, timestamp):

        # Check whether the current measurement
        # can safely continue the existing event.

        valid_measurement = (
            ear is not None
            and original.math.isfinite(ear)
            and original.math.isfinite(timestamp)
        )

        valid_gap = (
            self.previous_time is not None
            and 0 < timestamp - self.previous_time
            <= self.max_frame_gap
        )

        # ==================================
        # RECOVER UNSUCCESSFUL REOPENING
        # ==================================

        if (
            valid_measurement
            and valid_gap
            and self.state == "REOPENING"
            and ear <= self.closed_threshold
            and self.t1 is not None
            and self.t2 is not None
            and self.t3 is not None
            and timestamp - self.t3
            <= self.max_transition_time
        ):

            # Preserve original event timestamps.
            # Discard only the unsuccessful
            # reopening timestamp.

            self.t3 = None

            self.state = "CLOSED"

            self.recovered_reopenings += 1

            self.previous_ear = ear
            self.previous_time = timestamp

            return None

        # All other behaviour is inherited
        # from the original detector.

        return super().update(ear, timestamp)


# ==========================================
# 3. SYNTHETIC TESTING
# ==========================================

def run_tests():

    tests = []

    OPEN_THRESHOLD = 0.20626509510912003
    CLOSED_THRESHOLD = 0.1722364886663854

    def simulate(values, detector_class=BlinkDetector):

        detector = detector_class(
            OPEN_THRESHOLD,
            CLOSED_THRESHOLD
        )

        events = []

        for i, ear in enumerate(values):

            event = detector.update(
                ear,
                i * 0.04
            )

            if event is not None:
                events.append(event)

        detector.reset()

        return detector, events

    def check(name, condition):

        tests.append({
            "test": name,
            "passed": bool(condition)
        })

    # --------------------------------------
    # Test 1: Normal blink
    # --------------------------------------

    detector, events = simulate([
        0.29, 0.28, 0.19,
        0.10, 0.11, 0.18,
        0.27, 0.29
    ])

    check(
        "Normal blink preserved",
        len(events) == 1
        and detector.rejected_count == 0
    )

    # --------------------------------------
    # Test 2: Partial closure
    # --------------------------------------

    detector, events = simulate([
        0.29, 0.19, 0.18, 0.28
    ])

    check(
        "Partial closure rejected",
        len(events) == 0
        and detector.rejection_reasons[
            "PARTIAL_CLOSURE"
        ] == 1
    )

    # --------------------------------------
    # Test 3: Normal prolonged closure
    # --------------------------------------

    detector, events = simulate(
        [0.29, 0.19]
        + [0.08] * 50
        + [0.18, 0.29]
    )

    check(
        "Prolonged closure preserved",
        len(events) == 1
        and events[0]["closed_eye_time"] >= 1.0
    )

    # --------------------------------------
    # Test 4: Closing timeout
    # --------------------------------------

    detector, events = simulate(
        [0.29] + [0.18] * 20 + [0.29]
    )

    check(
        "Closing timeout retained",
        len(events) == 0
        and detector.rejection_reasons[
            "CLOSING_TIMEOUT"
        ] == 1
    )

    # --------------------------------------
    # Test 5: Reopening timeout
    # --------------------------------------

    detector, events = simulate(
        [0.29, 0.10]
        + [0.18] * 20
        + [0.29]
    )

    check(
        "Reopening timeout retained",
        len(events) == 0
        and detector.rejection_reasons[
            "REOPENING_TIMEOUT"
        ] == 1
    )

    # --------------------------------------
    # Test 6: Missing measurement
    # --------------------------------------

    detector, events = simulate([
        0.29, 0.19, 0.10, None, 0.29
    ])

    check(
        "Missing measurement protection",
        len(events) == 0
        and detector.rejection_reasons[
            "INVALID_MEASUREMENT"
        ] == 1
    )

    # --------------------------------------
    # Test 7: Excessive frame gap
    # --------------------------------------

    detector = BlinkDetector(
        OPEN_THRESHOLD,
        CLOSED_THRESHOLD
    )

    detector.update(0.29, 0.0)
    detector.update(0.10, 0.04)

    event = detector.update(0.29, 0.50)

    check(
        "Frame gap protection",
        event is None
        and detector.rejection_reasons[
            "FRAME_GAP"
        ] == 1
    )

    # --------------------------------------
    # Test 8: Unsuccessful reopening
    # --------------------------------------

    detector, events = simulate([
        0.29, 0.10, 0.18,
        0.10, 0.29
    ])

    check(
        "Unsuccessful reopening recovered",
        len(events) == 1
        and detector.recovered_reopenings == 1
        and detector.rejected_count == 0
    )

    # --------------------------------------
    # Test 9: Multiple unsuccessful reopenings
    # --------------------------------------

    detector, events = simulate([
        0.29, 0.10, 0.18,
        0.10, 0.18, 0.10,
        0.18, 0.10, 0.29
    ])

    check(
        "Multiple unsuccessful reopenings",
        len(events) == 1
        and detector.recovered_reopenings == 3
    )

    # --------------------------------------
    # Test 10: Reproduce original defect
    # --------------------------------------

    failure_sequence = (
        [0.29, 0.1963, 0.1712, 0.1861]
        + [0.1861] * 4
        + [0.1682]
        + [0.06] * 200
        + [0.1904, 0.2281, 0.29]
    )

    old_detector, old_events = simulate(
        failure_sequence,
        BaseBlinkDetector
    )

    new_detector, new_events = simulate(
        failure_sequence,
        BlinkDetector
    )

    check(
        "Original defect reproduced",
        len(old_events) == 0
        and old_detector.rejection_reasons[
            "AMBIGUOUS_REOPENING"
        ] == 1
    )

    check(
        "Prolonged closure recovered",
        len(new_events) == 1
        and new_events[0]["closed_eye_time"] >= 1.0
        and new_detector.recovered_reopenings == 1
    )

    # --------------------------------------
    # Test 12: Separate normal blinks
    # --------------------------------------

    detector, events = simulate([
        0.29, 0.10, 0.29,
        0.29, 0.10, 0.29
    ])

    check(
        "Separate blinks remain separate",
        len(events) == 2
    )

    # --------------------------------------
    # Test 13: Missing data during reopening
    # --------------------------------------

    detector, events = simulate([
        0.29, 0.10, 0.18,
        None, 0.10, 0.29
    ])

    check(
        "No recovery across missing data",
        len(events) == 0
        and detector.rejection_reasons[
            "INVALID_MEASUREMENT"
        ] == 1
    )

    # --------------------------------------
    # Test 14: Frame gap during reopening
    # --------------------------------------

    detector = BlinkDetector(
        OPEN_THRESHOLD,
        CLOSED_THRESHOLD
    )

    detector.update(0.29, 0.00)
    detector.update(0.10, 0.04)
    detector.update(0.18, 0.08)
    detector.update(0.10, 0.50)

    event = detector.update(0.29, 0.54)

    check(
        "No recovery across excessive frame gap",
        event is None
        and detector.rejection_reasons[
            "FRAME_GAP"
        ] == 1
    )

    # --------------------------------------
    # Test 15: Event timing consistency
    # --------------------------------------

    event = new_events[0] if new_events else None

    check(
        "Recovered event timing consistency",
        event is not None
        and event["start_time"]
        <= event["closed_start"]
        <= event["reopening_start"]
        <= event["end_time"]
        and abs(
            event["blink_duration"]
            - (
                event["closing_time"]
                + event["closed_eye_time"]
                + event["reopening_time"]
            )
        ) < 1e-8
    )

    # --------------------------------------
    # Test 16: Event output compatibility
    # --------------------------------------

    expected_fields = {
        "event_id",
        "start_time",
        "closed_start",
        "reopening_start",
        "end_time",
        "closing_time",
        "closed_eye_time",
        "reopening_time",
        "blink_duration"
    }

    check(
        "Existing event schema preserved",
        event is not None
        and set(event.keys()) == expected_fields
    )

    return tests, old_events, new_events


# ==========================================
# 4. MAIN PROGRAM
# ==========================================

def main():

    project = Path(__file__).resolve().parent.parent

    results = project / "results"

    results.mkdir(parents=True, exist_ok=True)

    print("=" * 65)
    print("REFINED BLINK DETECTOR V2")
    print("=" * 65)

    print("Detector version:", DETECTOR_VERSION)
    print("Base detector: Program 33")
    print("Threshold changes: No")
    print("Transition timeout changes: No")
    print("Webcam required: No")

    tests, old_events, new_events = run_tests()

    print("\n--- SYNTHETIC FUNCTIONAL TESTS ---")

    for i, test in enumerate(tests, start=1):

        status = (
            "PASS" if test["passed"] else "FAIL"
        )

        print(f"[{status}] {i}. {test['test']}")

    passed = sum(
        test["passed"] for test in tests
    )

    print(f"\nTests passed: {passed}/{len(tests)}")

    print("\n--- ORIGINAL DEFECT COMPARISON ---")

    print(
        "Original detector events:",
        len(old_events)
    )

    print(
        "Refined detector events:",
        len(new_events)
    )

    if new_events:

        print("\nRecovered synthetic event:")

        print(
            json.dumps(
                new_events[0],
                indent=4
            )
        )

    report = {
        "detector_version": DETECTOR_VERSION,
        "base_detector": "33_corrected_blink_detector",
        "tests": tests,
        "tests_passed": passed,
        "total_tests": len(tests),
        "all_tests_passed": passed == len(tests),
        "original_detector_events": old_events,
        "refined_detector_events": new_events,
        "thresholds_modified": False,
        "calibration_modified": False,
        "baseline_modified": False,
        "baseline_compatibility_verified": False,
        "recorded_data_replay_completed": False,
        "clinical_validation": False
    }

    timestamp = datetime.now().strftime(
        "%Y%m%d_%H%M%S_%f"
    )

    report_path = (
        results
        / f"refined_blink_detector_tests_{timestamp}.json"
    )

    report_path.write_text(
        json.dumps(report, indent=4),
        encoding="utf-8"
    )

    print("\n--- VERIFICATION SUMMARY ---")

    print("Report saved:", report_path)
    print("Calibration modified: No")
    print("Personalized baseline modified: No")
    print("Webcam opened: No")

    if passed != len(tests):

        raise RuntimeError(
            "Functional tests failed. Stop and inspect."
        )

    print("\nALL REFINED DETECTOR TESTS PASSED")


if __name__ == "__main__":

    main()

#python -m py_compile src/50_refined_blink_detector.py
#python src/50_refined_blink_detector.py