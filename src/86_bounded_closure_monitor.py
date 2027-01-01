import math
import csv
import argparse
import importlib

from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent

original = importlib.import_module("42_decision_engine")
replay_module = importlib.import_module(
    "85_generalized_closure_monitor"
)

MONITOR_VERSION = "3.0"

DEFAULT_AMBIGUITY_TOLERANCE = 0.20

WARNING_SECONDS = 1.0
ALERT_SECONDS = 2.0


class ContinuousClosureMonitor:

    def __init__(
        self,
        closed_threshold,
        open_threshold,
        max_frame_gap=0.2,
        ambiguity_tolerance=DEFAULT_AMBIGUITY_TOLERANCE
    ):

        self.closed_threshold = float(closed_threshold)
        self.open_threshold = float(open_threshold)
        self.max_frame_gap = float(max_frame_gap)
        self.ambiguity_tolerance = float(
            ambiguity_tolerance
        )

        if not (
            math.isfinite(self.closed_threshold)
            and math.isfinite(self.open_threshold)
            and 0 <= self.closed_threshold
            < self.open_threshold
        ):
            raise ValueError(
                "Invalid personalized EAR thresholds."
            )

        if not (
            math.isfinite(self.max_frame_gap)
            and self.max_frame_gap > 0
        ):
            raise ValueError("Invalid maximum frame gap.")

        if not (
            math.isfinite(self.ambiguity_tolerance)
            and self.ambiguity_tolerance > 0
        ):
            raise ValueError("Invalid ambiguity tolerance.")

        self.reset()

    def reset(self):

        self.closure_start = None
        self.last_low_timestamp = None
        self.previous_timestamp = None

    def clear_closure(self):

        self.closure_start = None
        self.last_low_timestamp = None

    @staticmethod
    def result(status, duration):

        return {
            "status": status,
            "closure_duration_seconds": duration
        }

    def update(
        self,
        timestamp,
        ear,
        valid_measurement=True
    ):

        # Reject invalid timestamps.

        if (
            not isinstance(timestamp, (int, float))
            or isinstance(timestamp, bool)
            or not math.isfinite(timestamp)
        ):

            self.reset()

            return self.result(
                "INSUFFICIENT_DATA", None
            )

        # Reject invalid EAR measurements.

        if (
            not valid_measurement
            or ear is None
            or not isinstance(ear, (int, float))
            or isinstance(ear, bool)
            or not math.isfinite(ear)
            or ear < 0
        ):

            self.reset()

            return self.result(
                "INSUFFICIENT_DATA", None
            )

        # Do not continue a closure across missing
        # frames or invalid timestamp intervals.

        if self.previous_timestamp is not None:

            gap = timestamp - self.previous_timestamp

            if gap <= 0 or gap > self.max_frame_gap:

                self.clear_closure()

                self.previous_timestamp = timestamp

                return self.result(
                    "INSUFFICIENT_DATA", None
                )

        self.previous_timestamp = timestamp

        # REGION 1: Confirmed open eye.

        if ear >= self.open_threshold:

            self.clear_closure()

        # REGION 2: Confirmed low EAR.

        elif ear <= self.closed_threshold:

            if (
                self.closure_start is None
                or (
                    self.last_low_timestamp is not None
                    and timestamp - self.last_low_timestamp
                    > self.ambiguity_tolerance
                )
            ):

                self.closure_start = timestamp

            self.last_low_timestamp = timestamp

        # REGION 3: Intermediate EAR.
        # Retain closure only for a bounded duration.

        elif self.closure_start is not None:

            if (
                timestamp - self.last_low_timestamp
                > self.ambiguity_tolerance
            ):

                self.clear_closure()

        # No active closure.

        if self.closure_start is None:

            return self.result(
                "NO_SUSTAINED_CLOSURE", 0.0
            )

        duration = timestamp - self.closure_start

        if duration >= ALERT_SECONDS:

            status = "CLOSURE_ALERT"

        elif duration >= WARNING_SECONDS:

            status = "CLOSURE_WARNING"

        else:

            status = "CLOSURE_IN_PROGRESS"

        return self.result(status, duration)


def run_unit_tests():

    passed = 0
    total = 0

    def check(name, condition):

        nonlocal passed, total

        total += 1

        if condition:

            passed += 1
            print(f"[PASS] {name}")

        else:

            print(f"[FAIL] {name}")

    def new_monitor():

        return ContinuousClosureMonitor(
            closed_threshold=0.13,
            open_threshold=0.22,
            max_frame_gap=0.2,
            ambiguity_tolerance=0.2
        )

    print("\nBOUNDED CLOSURE MONITOR TESTS")
    print("=" * 65)

    # Test 1: Open eyes.

    monitor = new_monitor()

    result = monitor.update(0.0, 0.28)

    check(
        "Normal open eyes",
        result["status"] == "NO_SUSTAINED_CLOSURE"
    )

    # Test 2: Intermediate EAR cannot initiate closure.

    monitor = new_monitor()

    for i in range(31):

        result = monitor.update(i / 20, 0.17)

    check(
        "Intermediate EAR cannot initiate closure",
        result["closure_duration_seconds"] == 0
    )

    # Test 3: Short blink.

    monitor = new_monitor()

    monitor.update(0.0, 0.28)
    monitor.update(0.05, 0.10)

    result = monitor.update(0.15, 0.28)

    check(
        "Normal blink resets without alert",
        result["status"] == "NO_SUSTAINED_CLOSURE"
    )

    # Test 4: One-second warning.

    monitor = new_monitor()

    for i in range(22):

        result = monitor.update(i / 20, 0.10)

    check(
        "One-second warning",
        result["status"] == "CLOSURE_WARNING"
    )

    # Test 5: Two-second alert.

    monitor = new_monitor()

    for i in range(42):

        result = monitor.update(i / 20, 0.10)

    check(
        "Two-second alert",
        result["status"] == "CLOSURE_ALERT"
    )

    # Test 6: Brief EAR fluctuations.

    monitor = new_monitor()

    for i in range(61):

        ear = 0.10 if i % 2 == 0 else 0.17

        result = monitor.update(i / 20, ear)

    check(
        "Brief EAR fluctuations preserve closure",
        result["status"] == "CLOSURE_ALERT"
    )

    # Test 7: Reopening.

    result = monitor.update(3.05, 0.28)

    check(
        "Confirmed reopening resets alert",
        result["status"] == "NO_SUSTAINED_CLOSURE"
    )

    # Test 8: Prolonged intermediate EAR.

    monitor = new_monitor()

    monitor.update(0.0, 0.10)

    for i in range(1, 61):

        result = monitor.update(i / 20, 0.17)

    check(
        "Prolonged ambiguity cancels closure",
        result["status"] == "NO_SUSTAINED_CLOSURE"
        and monitor.closure_start is None
    )

    # Test 9: Closure restarts after ambiguity.

    result = monitor.update(3.05, 0.10)

    check(
        "New low EAR starts a fresh closure",
        result["closure_duration_seconds"] == 0
    )

    # Test 10: Missing measurement.

    monitor = new_monitor()

    monitor.update(0.0, 0.10)

    result = monitor.update(0.05, None, False)

    check(
        "Missing measurement resets closure",
        result["status"] == "INSUFFICIENT_DATA"
        and monitor.closure_start is None
    )

    # Test 11: Excessive frame gap.

    monitor = new_monitor()

    monitor.update(0.0, 0.10)

    result = monitor.update(0.5, 0.10)

    check(
        "Excessive frame gap resets closure",
        result["status"] == "INSUFFICIENT_DATA"
        and monitor.closure_start is None
    )

    # Test 12: Repeated timestamp.

    monitor = new_monitor()

    monitor.update(0.1, 0.10)

    result = monitor.update(0.1, 0.10)

    check(
        "Repeated timestamp rejected",
        result["status"] == "INSUFFICIENT_DATA"
    )

    # Test 13: Invalid EAR.

    monitor = new_monitor()

    result = monitor.update(0.0, float("nan"))

    check(
        "Invalid EAR rejected",
        result["status"] == "INSUFFICIENT_DATA"
    )

    # Test 14: Invalid timestamp.

    monitor = new_monitor()

    result = monitor.update(float("nan"), 0.10)

    check(
        "Invalid timestamp rejected",
        result["status"] == "INSUFFICIENT_DATA"
    )

    # Test 15: Different personalized thresholds.

    monitor = ContinuousClosureMonitor(
        closed_threshold=0.18,
        open_threshold=0.25
    )

    for i in range(61):

        ear = 0.15 if i % 2 == 0 else 0.21

        result = monitor.update(i / 20, ear)

    check(
        "Different participant thresholds supported",
        result["status"] == "CLOSURE_ALERT"
    )

    # Test 16: Invalid threshold ordering.

    rejected = False

    try:

        ContinuousClosureMonitor(
            closed_threshold=0.25,
            open_threshold=0.15
        )

    except ValueError:

        rejected = True

    check(
        "Invalid threshold ordering rejected",
        rejected
    )

    # Test 17: Invalid ambiguity tolerance.

    rejected = False

    try:

        ContinuousClosureMonitor(
            closed_threshold=0.13,
            open_threshold=0.22,
            ambiguity_tolerance=-0.1
        )

    except ValueError:

        rejected = True

    check(
        "Invalid ambiguity tolerance rejected",
        rejected
    )

    # Test 18: Ambiguity boundary.

    monitor = new_monitor()

    monitor.update(0.0, 0.10)
    monitor.update(0.1, 0.17)

    result = monitor.update(0.2, 0.17)

    check(
        "Closure retained at tolerance boundary",
        result["status"] == "CLOSURE_IN_PROGRESS"
    )

    # Test 19: Ambiguity exceeds boundary.

    result = monitor.update(0.21, 0.17)

    check(
        "Closure cancelled beyond tolerance boundary",
        result["status"] == "NO_SUSTAINED_CLOSURE"
    )

    # Test 20: Closure cannot survive invalid data.

    monitor = new_monitor()

    for i in range(42):

        result = monitor.update(i / 20, 0.10)

    result = monitor.update(2.1, None, False)

    check(
        "Active alert cleared by invalid measurement",
        result["status"] == "INSUFFICIENT_DATA"
        and monitor.closure_start is None
    )

    print("=" * 65)
    print(f"Unit tests passed: {passed}/{total}")

    if passed != total:

        raise RuntimeError("Unit tests failed.")


def run_regression_tests():

    # Historical recordings are test fixtures only.
    # The monitoring class has no participant-specific
    # thresholds or participant IDs.

    sessions = [
        {
            "name": "P002 controlled",
            "path": (
                "logs/Experimental_Baseline_V3/P002/"
                "live_monitoring_frames_"
                "20261216_194851_517088.csv"
            ),
            "closed": 0.1359069287776947,
            "open": 0.21132780745625493,
            "expected_alerts": 2,
            "expected_frames": 5550
        },
        {
            "name": "P002 natural",
            "path": (
                "logs/Experimental_Baseline_V3/P002/"
                "live_monitoring_frames_"
                "20261216_004739_833715.csv"
            ),
            "closed": 0.1359069287776947,
            "open": 0.21132780745625493,
            "expected_alerts": 0,
            "expected_frames": 9537
        },
        {
            "name": "P001 natural",
            "path": (
                "logs/MultiParticipant_V3/P001/"
                "live_monitoring_frames_"
                "20261214_011245_292273.csv"
            ),
            "closed": 0.1722364886663854,
            "open": 0.20626509510912003,
            "expected_alerts": 0,
            "expected_frames": 5908
        }
    ]

    passed = 0
    total_frames = 0

    print("\nRECORDED SESSION REGRESSION TESTS")
    print("=" * 65)

    for session in sessions:

        path = ROOT / session["path"]

        with path.open(
            encoding="utf-8-sig",
            newline=""
        ) as file:

            rows = list(csv.DictReader(file))

        old_monitor = original.ContinuousClosureMonitor(
            closed_threshold=session["closed"],
            max_frame_gap=0.2
        )

        new_monitor = ContinuousClosureMonitor(
            closed_threshold=session["closed"],
            open_threshold=session["open"],
            max_frame_gap=0.2
        )

        old_result = replay_module.replay_monitor(
            old_monitor, rows
        )

        new_result = replay_module.replay_monitor(
            new_monitor, rows
        )

        alert_count = len(new_result["episodes"])

        total_frames += len(rows)

        success = (
            len(rows) == session["expected_frames"]
            and old_result["duration_mismatches"] == 0
            and len(old_result["episodes"]) == 0
            and alert_count == session["expected_alerts"]
            and all(
                event["recovery_time"] is not None
                for event in new_result["episodes"]
            )
        )

        if success:

            passed += 1

        print("\nSession:", session["name"])
        print("Frames:", len(rows))

        print(
            "Original alerts:",
            len(old_result["episodes"])
        )

        print("Corrected alerts:", alert_count)

        print(
            "Expected alerts:",
            session["expected_alerts"]
        )

        print(
            "Maximum corrected closure:",
            round(new_result["maximum_duration"], 4)
        )

        print(
            "Original duration mismatches:",
            old_result["duration_mismatches"]
        )

        for event in new_result["episodes"]:

            print("Alert episode:", event)

        print(
            "Result:",
            "PASS" if success else "FAIL"
        )

    print("\n" + "=" * 65)

    print("Total frames replayed:", total_frames)

    print(
        f"Regression tests passed: "
        f"{passed}/{len(sessions)}"
    )

    print("Baseline files modified: False")
    print("Participant profiles modified: False")
    print("Live runtime modified: False")
    print("Clinical validation: False")

    if passed != len(sessions):

        raise RuntimeError(
            "Regression verification failed."
        )


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--mode",
        choices=["test", "regression"],
        default="test"
    )

    args = parser.parse_args()

    run_unit_tests()

    if args.mode == "regression":

        run_regression_tests()


if __name__ == "__main__":

    main()