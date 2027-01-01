
import csv
import json
import math

from collections import Counter
from pathlib import Path
from statistics import mean


# ==========================================
# 1. CORRECTED BLINK DETECTOR
# ==========================================

class BlinkDetector:

    def __init__(
        self,
        open_threshold,
        closed_threshold,
        max_frame_gap=0.20,
        max_transition_time=0.50
    ):

        if not 0 <= closed_threshold < open_threshold:
            raise ValueError("Invalid EAR thresholds.")

        self.open_threshold = open_threshold
        self.closed_threshold = closed_threshold

        self.max_frame_gap = max_frame_gap
        self.max_transition_time = max_transition_time

        self.state = "UNKNOWN"

        self.t1 = None
        self.t2 = None
        self.t3 = None

        self.previous_ear = None
        self.previous_time = None

        self.blink_count = 0
        self.rejected_count = 0

        self.rejection_reasons = Counter()

    # --------------------------------------
    # Clear current event
    # --------------------------------------

    def clear_event(self):

        self.t1 = None
        self.t2 = None
        self.t3 = None

    # --------------------------------------
    # Reject incomplete or ambiguous event
    # --------------------------------------

    def reject(self, reason):

        if self.t1 is not None:

            self.rejected_count += 1
            self.rejection_reasons[reason] += 1

        self.clear_event()

    # --------------------------------------
    # Reset detector
    # --------------------------------------

    def reset(self, reason="SESSION_ENDED"):

        self.reject(reason)

        self.state = "UNKNOWN"

        self.previous_ear = None
        self.previous_time = None

    # --------------------------------------
    # Estimate threshold crossing time
    # --------------------------------------

    def crossing_time(self, ear, timestamp, threshold):

        if (
            self.previous_ear is None
            or self.previous_time is None
        ):
            return timestamp

        difference = ear - self.previous_ear

        if abs(difference) < 1e-8:
            return timestamp

        fraction = (
            threshold - self.previous_ear
        ) / difference

        fraction = max(0.0, min(1.0, fraction))

        return self.previous_time + fraction * (
            timestamp - self.previous_time
        )

    # --------------------------------------
    # Update detector
    # --------------------------------------

    def update(self, ear, timestamp):

        if ear is None or not math.isfinite(ear):

            self.reset("INVALID_MEASUREMENT")
            return None

        if self.previous_time is not None:

            gap = timestamp - self.previous_time

            if gap <= 0 or gap > self.max_frame_gap:

                self.reset("FRAME_GAP")

        event = None

        # STATE 1: UNKNOWN

        if self.state == "UNKNOWN":

            if ear >= self.open_threshold:

                self.state = "OPEN"

        # STATE 2: OPEN

        elif self.state == "OPEN":

            if ear < self.open_threshold:

                self.t1 = self.crossing_time(
                    ear,
                    timestamp,
                    self.open_threshold
                )

                self.state = "CLOSING"

                if ear <= self.closed_threshold:

                    self.t2 = self.crossing_time(
                        ear,
                        timestamp,
                        self.closed_threshold
                    )

                    self.state = "CLOSED"

        # STATE 3: CLOSING

        elif self.state == "CLOSING":

            if ear <= self.closed_threshold:

                crossing = self.crossing_time(
                    ear,
                    timestamp,
                    self.closed_threshold
                )

                if (
                    crossing - self.t1
                    > self.max_transition_time
                ):

                    self.reject("CLOSING_TIMEOUT")
                    self.state = "UNKNOWN"

                else:

                    self.t2 = crossing
                    self.state = "CLOSED"

            elif ear >= self.open_threshold:

                self.reject("PARTIAL_CLOSURE")
                self.state = "OPEN"

            elif (
                timestamp - self.t1
                > self.max_transition_time
            ):

                self.reject("CLOSING_TIMEOUT")
                self.state = "UNKNOWN"

        # STATE 4: CLOSED

        elif self.state == "CLOSED":

            if ear > self.closed_threshold:

                self.t3 = self.crossing_time(
                    ear,
                    timestamp,
                    self.closed_threshold
                )

                self.state = "REOPENING"

        # STATE 5: REOPENING

        if self.state == "REOPENING":

            if ear >= self.open_threshold:

                t4 = self.crossing_time(
                    ear,
                    timestamp,
                    self.open_threshold
                )

                if (
                    t4 - self.t3
                    > self.max_transition_time
                ):

                    self.reject("REOPENING_TIMEOUT")

                elif (
                    self.t1 is not None
                    and self.t2 is not None
                    and self.t3 is not None
                    and self.t1 <= self.t2
                    <= self.t3 <= t4
                    and t4 > self.t1
                ):

                    self.blink_count += 1

                    event = {
                        "event_id": self.blink_count,
                        "start_time": self.t1,
                        "closed_start": self.t2,
                        "reopening_start": self.t3,
                        "end_time": t4,
                        "closing_time": self.t2 - self.t1,
                        "closed_eye_time": self.t3 - self.t2,
                        "reopening_time": t4 - self.t3,
                        "blink_duration": t4 - self.t1
                    }

                    self.clear_event()

                else:

                    self.reject("INVALID_EVENT_TIMING")

                self.state = "OPEN"

            elif ear <= self.closed_threshold:

                self.reject("AMBIGUOUS_REOPENING")
                self.state = "UNKNOWN"

            elif (
                timestamp - self.t3
                > self.max_transition_time
            ):

                self.reject("REOPENING_TIMEOUT")
                self.state = "UNKNOWN"

        self.previous_ear = ear
        self.previous_time = timestamp

        return event


# ==========================================
# 2. SYNTHETIC FUNCTIONAL TESTS
# ==========================================

def run_tests():

    tests = []

    def simulate(values):

        detector = BlinkDetector(0.2063, 0.1496)

        events = []

        for i, ear in enumerate(values):

            event = detector.update(ear, i * 0.04)

            if event is not None:
                events.append(event)

        detector.reset()

        return detector, events

    # Test 1: Normal blink

    detector, events = simulate([
        0.29, 0.28, 0.19, 0.10,
        0.11, 0.18, 0.27, 0.29
    ])

    tests.append({
        "test": "Normal blink",
        "passed": len(events) == 1
    })

    # Test 2: Partial closure

    detector, events = simulate([
        0.29, 0.19, 0.18, 0.28
    ])

    tests.append({
        "test": "Partial closure",
        "passed": (
            len(events) == 0
            and detector.rejection_reasons[
                "PARTIAL_CLOSURE"
            ] == 1
        )
    })

    # Test 3: Prolonged closure

    detector, events = simulate(
        [0.29, 0.19]
        + [0.08] * 50
        + [0.18, 0.29]
    )

    tests.append({
        "test": "Prolonged closure",
        "passed": (
            len(events) == 1
            and events[0]["closed_eye_time"] >= 1.0
        )
    })

    # Test 4: Closing timeout

    detector, events = simulate(
        [0.29] + [0.18] * 20 + [0.29]
    )

    tests.append({
        "test": "Closing timeout",
        "passed": (
            len(events) == 0
            and detector.rejection_reasons[
                "CLOSING_TIMEOUT"
            ] == 1
        )
    })

    # Test 5: Reopening timeout

    detector, events = simulate(
        [0.29, 0.10]
        + [0.18] * 20
        + [0.29]
    )

    tests.append({
        "test": "Reopening timeout",
        "passed": (
            len(events) == 0
            and detector.rejection_reasons[
                "REOPENING_TIMEOUT"
            ] == 1
        )
    })

    # Test 6: Missing measurement

    detector, events = simulate([
        0.29, 0.19, 0.10, None, 0.29
    ])

    tests.append({
        "test": "Missing measurement",
        "passed": (
            len(events) == 0
            and detector.rejection_reasons[
                "INVALID_MEASUREMENT"
            ] == 1
        )
    })

    # Test 7: Excessive frame gap

    detector = BlinkDetector(0.2063, 0.1496)

    detector.update(0.29, 0.0)
    detector.update(0.10, 0.04)

    event = detector.update(0.29, 0.50)

    tests.append({
        "test": "Excessive frame gap",
        "passed": (
            event is None
            and detector.rejection_reasons[
                "FRAME_GAP"
            ] == 1
        )
    })

    # Test 8: Ambiguous reopening

    detector, events = simulate([
        0.29, 0.10, 0.18, 0.10, 0.29
    ])

    tests.append({
        "test": "Ambiguous reopening",
        "passed": (
            len(events) == 0
            and detector.rejection_reasons[
                "AMBIGUOUS_REOPENING"
            ] == 1
        )
    })

    return tests


# ==========================================
# 3. OFFLINE REPLAY
# ==========================================

def replay(
    frames,
    open_threshold,
    closed_threshold,
    max_transition_time
):

    detector = BlinkDetector(
        open_threshold,
        closed_threshold,
        max_transition_time=max_transition_time
    )

    events = []

    for row in frames:

        timestamp = float(row["timestamp_seconds"])

        ear = None

        if (
            row["valid_measurement"] == "1"
            and row["face_count"] == "1"
            and row["average_ear"]
        ):

            ear = float(row["average_ear"])

        event = detector.update(ear, timestamp)

        if event is not None:

            events.append(event)

    detector.reset()

    def average(key):

        if not events:
            return None

        return mean(event[key] for event in events)

    attempts = (
        detector.blink_count
        + detector.rejected_count
    )

    return {
        "open_threshold": open_threshold,
        "closed_threshold": closed_threshold,
        "max_transition_seconds": (
            max_transition_time
            if math.isfinite(max_transition_time)
            else None
        ),
        "complete_events": detector.blink_count,
        "rejected_events": detector.rejected_count,
        "rejection_percent": (
            100 * detector.rejected_count / attempts
            if attempts else None
        ),
        "rejection_reasons": dict(
            detector.rejection_reasons
        ),
        "mean_blink_duration": average(
            "blink_duration"
        ),
        "mean_closing_time": average(
            "closing_time"
        ),
        "mean_closed_eye_time": average(
            "closed_eye_time"
        ),
        "mean_reopening_time": average(
            "reopening_time"
        ),
        "short_closure_candidates": sum(
            e["closed_eye_time"] < 0.5
            for e in events
        ),
        "extended_closures": sum(
            0.5 <= e["closed_eye_time"] < 1.0
            for e in events
        ),
        "prolonged_closures": sum(
            e["closed_eye_time"] >= 1.0
            for e in events
        ),
        "long_closing_transitions": sum(
            e["closing_time"] > 0.5
            for e in events
        ),
        "long_reopening_transitions": sum(
            e["reopening_time"] > 0.5
            for e in events
        )
    }


# ==========================================
# 4. MAIN PROGRAM
# ==========================================

def main():

    project = Path(__file__).resolve().parent.parent

    logs = project / "logs"
    results = project / "results"

    results.mkdir(parents=True, exist_ok=True)

    session_id = "20261209_165508_620706"

    frame_file = (
        logs / f"synchronized_frames_{session_id}.csv"
    )

    profile_file = (
        project / "baseline" / "profiles"
        / "P001" / "profile.json"
    )

    metadata_file = (
        logs / f"synchronized_session_{session_id}.json"
    )

    profile = json.loads(
        profile_file.read_text(encoding="utf-8")
    )

    metadata = json.loads(
        metadata_file.read_text(encoding="utf-8")
    )

    if metadata["participant_id"] != profile["participant_id"]:
        raise ValueError("Participant mismatch.")

    if (
        metadata["calibration_session_id"]
        != profile["calibration_session_id"]
    ):
        raise ValueError("Calibration mismatch.")

    calibration = profile["calibration_thresholds"]

    original_open = calibration["open_threshold"]
    original_closed = calibration["closed_threshold"]

    open_median = calibration["open_ear_median"]
    closed_median = calibration["closed_ear_median"]

    ear_range = open_median - closed_median

    candidate_open = closed_median + 0.65 * ear_range

    candidate_closed = closed_median + 0.40 * ear_range

    second_closed = closed_median + 0.50 * ear_range

    print("\n--- Synthetic Functional Tests ---")

    tests = run_tests()

    for test in tests:

        status = "PASS" if test["passed"] else "FAIL"

        print(test["test"], ":", status)

    passed = sum(test["passed"] for test in tests)

    print(f"\nTests passed: {passed}/{len(tests)}")

    if passed != len(tests):

        raise RuntimeError(
            "Functional tests failed. Stop and inspect."
        )

    with open(
        frame_file,
        newline="",
        encoding="utf-8-sig"
    ) as file:

        frames = list(csv.DictReader(file))

    print("\nRecorded frames:", len(frames))

    configurations = [
        (
            "ORIGINAL_REFERENCE",
            original_open,
            original_closed,
            math.inf
        ),
        (
            "THRESHOLD_ONLY",
            candidate_open,
            candidate_closed,
            math.inf
        ),
        (
            "TIMEOUT_ONLY",
            original_open,
            original_closed,
            0.50
        ),
        (
            "CORRECTED_MODERATE",
            candidate_open,
            candidate_closed,
            0.50
        ),
        (
            "CORRECTED_HIGHER",
            candidate_open,
            second_closed,
            0.50
        )
    ]

    comparisons = []

    for name, open_t, closed_t, timeout in configurations:

        report = replay(
            frames,
            open_t,
            closed_t,
            timeout
        )

        report["configuration"] = name

        comparisons.append(report)

        print("\n---", name, "---")

        print(json.dumps(report, indent=2))

    final_report = {
        "participant_id": "P001",
        "session_id": session_id,
        "functional_tests": tests,
        "tests_passed": passed,
        "total_tests": len(tests),
        "comparisons": comparisons,
        "ground_truth_available": False,
        "calibration_modified": False,
        "baseline_accepted": False,
        "clinical_validation": False
    }

    report_path = (
        results
        / f"corrected_detector_test_{session_id}.json"
    )

    report_path.write_text(
        json.dumps(final_report, indent=2),
        encoding="utf-8"
    )

    print("\n--- OFFLINE TESTING COMPLETED ---")

    print("Report saved:", report_path)
    print("Calibration modified: No")
    print("Baseline accepted: No")
    print("Webcam used: No")


if __name__ == "__main__":

    main()


#python -m py_compile src/33_corrected_blink_detector.py
#python src/33_corrected_blink_detector.py