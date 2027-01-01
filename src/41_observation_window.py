
import csv
import json
import math
import statistics
import importlib

from collections import deque
from pathlib import Path
from datetime import datetime


# ==========================================================
# 1. PROJECT CONFIGURATION
# ==========================================================

PROJECT = Path(__file__).resolve().parents[1]

LOGS = PROJECT / "logs"
RESULTS = PROJECT / "results"

PARTICIPANT_ID = "P001"

WINDOW_DURATION = 300.0
UPDATE_INTERVAL = 5.0

SHORT_CLOSURE_LIMIT = 0.5
LONG_CLOSURE_LIMIT = 1.0

MINIMUM_BLINKS = 2

KNOWN_STATES = {
    "OPEN",
    "CLOSING",
    "CLOSED",
    "REOPENING"
}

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
# 2. REUSABLE OBSERVATION WINDOW
# ==========================================================

class ObservationWindow:

    def __init__(
        self,
        duration=300.0,
        max_frame_gap=0.2,
        minimum_coverage=90.0
    ):

        self.duration = float(duration)

        self.max_frame_gap = float(max_frame_gap)

        self.minimum_coverage = float(
            minimum_coverage
        )

        self.frames = deque()

        self.events = deque()

        self.latest_timestamp = None

        self.recording_start = 0.0

    # ------------------------------------------------------
    # Add a new frame
    # ------------------------------------------------------

    def add_frame(
        self,
        timestamp,
        valid_measurement,
        state
    ):

        timestamp = float(timestamp)

        if not math.isfinite(timestamp):

            raise ValueError(
                "Invalid frame timestamp."
            )

        if timestamp < self.recording_start:

            raise ValueError(
                "Frame precedes recording start."
            )

        if self.latest_timestamp is not None:

            if timestamp <= self.latest_timestamp:

                raise ValueError(
                    "Frame timestamps must increase."
                )

        self.frames.append({
            "timestamp": timestamp,
            "valid": bool(valid_measurement),
            "state": str(state)
        })

        self.latest_timestamp = timestamp

        self.remove_old_data(timestamp)

    # ------------------------------------------------------
    # Add a completed blink or closure event
    # ------------------------------------------------------

    def add_event(self, event):

        required_fields = [
            "start_time",
            "closed_start",
            "reopening_start",
            "end_time",
            "closing_time",
            "closed_eye_time",
            "reopening_time",
            "blink_duration"
        ]

        data = {
            key: float(event[key])

            for key in required_fields
        }

        if not all(
            math.isfinite(value)
            for value in data.values()
        ):

            raise ValueError(
                "Invalid event measurement."
            )

        if not (
            data["start_time"]
            <= data["closed_start"]
            <= data["reopening_start"]
            <= data["end_time"]
        ):

            raise ValueError(
                "Invalid event timestamp ordering."
            )

        expected_durations = {
            "closing_time": (
                data["closed_start"]
                - data["start_time"]
            ),
            "closed_eye_time": (
                data["reopening_start"]
                - data["closed_start"]
            ),
            "reopening_time": (
                data["end_time"]
                - data["reopening_start"]
            ),
            "blink_duration": (
                data["end_time"]
                - data["start_time"]
            )
        }

        for key, expected in (
            expected_durations.items()
        ):

            if not math.isclose(
                data[key],
                expected,
                rel_tol=0,
                abs_tol=0.00001
            ):

                raise ValueError(
                    f"Inconsistent event duration: {key}"
                )

        if data["blink_duration"] <= 0:

            raise ValueError(
                "Event duration must be positive."
            )

        if self.latest_timestamp is None:

            raise ValueError(
                "Add frames before adding events."
            )

        if (
            data["end_time"]
            > self.latest_timestamp + 0.00001
        ):

            raise ValueError(
                "Event ends after the latest frame."
            )

        if self.events:

            if (
                data["start_time"]
                < self.events[-1]["end_time"] - 0.00001
            ):

                raise ValueError(
                    "Overlapping or unordered events."
                )

        self.events.append(data)

    # ------------------------------------------------------
    # Remove measurements outside the window
    # ------------------------------------------------------

    def remove_old_data(self, current_time):

        cutoff = current_time - self.duration

        # Keep one preceding frame so intervals crossing
        # the window boundary can be clipped correctly.

        while (
            len(self.frames) > 1
            and self.frames[1]["timestamp"] <= cutoff
        ):

            self.frames.popleft()

        while (
            self.events
            and self.events[0]["end_time"] < cutoff
        ):

            self.events.popleft()

    # ------------------------------------------------------
    # Calculate observation coverage
    # ------------------------------------------------------

    def calculate_coverage(
        self,
        window_start,
        window_end
    ):

        valid_time = 0.0

        known_time = 0.0

        closed_time = 0.0

        large_gaps = 0

        frames = list(self.frames)

        for previous, current in zip(
            frames,
            frames[1:]
        ):

            t1 = previous["timestamp"]

            t2 = current["timestamp"]

            gap = t2 - t1

            interval_start = max(
                t1,
                window_start
            )

            interval_end = min(
                t2,
                window_end
            )

            interval = (
                interval_end - interval_start
            )

            if interval <= 0:

                continue

            if gap > self.max_frame_gap:

                large_gaps += 1

                continue

            if not (
                previous["valid"]
                and current["valid"]
            ):

                continue

            valid_time += interval

            state = previous["state"]

            if state in KNOWN_STATES:

                known_time += interval

                if state == "CLOSED":

                    closed_time += interval

        return {
            "valid_observation_seconds": valid_time,
            "known_state_seconds": known_time,
            "closed_state_seconds": closed_time,
            "large_frame_gaps": large_gaps
        }

    # ------------------------------------------------------
    # Calculate all eight eye parameters
    # ------------------------------------------------------

    def calculate_features(self, current_time):

        current_time = float(current_time)

        if not math.isfinite(current_time):

            raise ValueError(
                "Invalid window end time."
            )

        elapsed = (
            current_time - self.recording_start
        )

        if elapsed < self.duration:

            return {
                "status": "WINDOW_WARMING_UP",
                "elapsed_seconds": elapsed,
                "required_seconds": self.duration,
                "remaining_seconds": (
                    self.duration - elapsed
                ),
                "features": {}
            }

        window_end = current_time

        window_start = (
            window_end - self.duration
        )

        self.remove_old_data(current_time)

        coverage = self.calculate_coverage(
            window_start,
            window_end
        )

        valid_time = coverage[
            "valid_observation_seconds"
        ]

        known_time = coverage[
            "known_state_seconds"
        ]

        closed_time = coverage[
            "closed_state_seconds"
        ]

        valid_coverage = (
            valid_time / self.duration * 100
        )

        known_coverage = (
            known_time / self.duration * 100
        )

        observation = {
            **coverage,
            "window_start": window_start,
            "window_end": window_end,
            "window_duration_seconds": self.duration,
            "time_coverage_percent": valid_coverage,
            "known_state_coverage_percent": (
                known_coverage
            )
        }

        if (
            valid_coverage < self.minimum_coverage
            or known_coverage < self.minimum_coverage
        ):

            return {
                "status": "INSUFFICIENT_COVERAGE",
                "observation": observation,
                "features": {}
            }

        # Only use events fully contained in the window.

        window_events = [

            event

            for event in self.events

            if (
                event["start_time"] >= window_start
                and event["end_time"] <= window_end
            )
        ]

        blink_candidates = [

            event

            for event in window_events

            if event["closed_eye_time"]
            < SHORT_CLOSURE_LIMIT
        ]

        extended_closures = [

            event

            for event in window_events

            if (
                SHORT_CLOSURE_LIMIT
                <= event["closed_eye_time"]
                < LONG_CLOSURE_LIMIT
            )
        ]

        prolonged_closures = [

            event

            for event in window_events

            if event["closed_eye_time"]
            >= LONG_CLOSURE_LIMIT
        ]

        features = {
            "blink_duration": None,
            "eye_closing_time": None,
            "eye_reopening_time": None,
            "closed_eye_time": None,
            "long_closure_count": len(
                prolonged_closures
            ),
            "blink_rate": (
                len(blink_candidates)
                / (valid_time / 60)
            ),
            "blink_variability": None,
            "perclos": (
                closed_time / known_time * 100
            )
        }

        # Timing statistics require enough completed
        # blink candidates.

        if len(blink_candidates) >= MINIMUM_BLINKS:

            durations = [

                event["blink_duration"]

                for event in blink_candidates
            ]

            features["blink_duration"] = (
                statistics.mean(durations)
            )

            features["eye_closing_time"] = (
                statistics.mean(
                    event["closing_time"]

                    for event in blink_candidates
                )
            )

            features["eye_reopening_time"] = (
                statistics.mean(
                    event["reopening_time"]

                    for event in blink_candidates
                )
            )

            features["closed_eye_time"] = (
                statistics.mean(
                    event["closed_eye_time"]

                    for event in blink_candidates
                )
            )

            features["blink_variability"] = (
                statistics.pstdev(durations)
            )

        return {
            "status": "FEATURES_AVAILABLE",
            "features": features,
            "observation": observation,
            "blink_candidates": len(
                blink_candidates
            ),
            "extended_closures": len(
                extended_closures
            ),
            "prolonged_closures": len(
                prolonged_closures
            ),
            "complete_events": len(
                window_events
            )
        }


# ==========================================================
# 3. CSV HELPERS
# ==========================================================

def load_csv(path):

    with open(
        path,
        "r",
        encoding="utf-8-sig",
        newline=""
    ) as file:

        return list(csv.DictReader(file))


def valid_frame(row):

    try:

        return (
            row["valid_measurement"] == "1"
            and int(row["face_count"]) == 1
            and all(
                math.isfinite(float(row[key]))
                and float(row[key]) >= 0

                for key in [
                    "right_ear",
                    "left_ear",
                    "average_ear"
                ]
            )
        )

    except (ValueError, TypeError, KeyError):

        return False


# ==========================================================
# 4. REPLAY EXISTING BASELINE RECORDINGS
# ==========================================================

def replay_session(
    session_id,
    baseline
):

    frame_path = (
        LOGS
        / f"synchronized_frames_{session_id}.csv"
    )

    event_path = (
        LOGS
        / f"blink_events_{session_id}.csv"
    )

    frames = load_csv(frame_path)

    events = load_csv(event_path)

    configuration = baseline["configuration"]

    window = ObservationWindow(
        duration=baseline[
            "reference_duration_seconds"
        ],
        max_frame_gap=configuration[
            "max_frame_gap_seconds"
        ],
        minimum_coverage=baseline["profile"][
            "minimum_time_coverage_percent"
        ]
    )

    event_index = 0

    for frame in frames:

        timestamp = float(
            frame["timestamp_seconds"]
        )

        window.add_frame(
            timestamp=timestamp,
            valid_measurement=valid_frame(frame),
            state=frame["current_state"]
        )

        # Release completed events only when their
        # end timestamp has been reached.

        while event_index < len(events):

            event = events[event_index]

            event_end = float(
                event["end_time"]
            )

            if event_end > timestamp + 0.00001:

                break

            window.add_event(event)

            event_index += 1

    if event_index != len(events):

        raise ValueError(
            "Not all completed events were replayed."
        )

    result = window.calculate_features(
        baseline["reference_duration_seconds"]
    )

    return result


# ==========================================================
# 5. VERIFY FEATURE REPRODUCTION
# ==========================================================

def verify_reproduction(
    result,
    expected_features
):

    checks = []

    if result["status"] != "FEATURES_AVAILABLE":

        raise ValueError(
            "Observation features unavailable."
        )

    print("\n--- FEATURE REPRODUCTION ---")

    print(
        f"{'Parameter':24s}"
        f"{'Expected':>13s}"
        f"{'Replayed':>13s}"
        f"{'Result':>10s}"
    )

    for name, expected in (
        expected_features.items()
    ):

        actual = result["features"][name]

        passed = (
            actual is not None
            and math.isclose(
                actual,
                expected,
                rel_tol=0,
                abs_tol=0.00001
            )
        )

        checks.append({
            "parameter": name,
            "expected": expected,
            "actual": actual,
            "passed": passed
        })

        actual_text = (
            f"{actual:.6f}"
            if actual is not None
            else "N/A"
        )

        print(
            f"{name:24s}"
            f"{expected:13.6f}"
            f"{actual_text:>13s}"
            f"{'PASS' if passed else 'FAIL':>10s}"
        )

    return checks


# ==========================================================
# 6. SYNTHETIC OBSERVATION WINDOW TESTS
# ==========================================================

def run_window_tests():

    tests = []

    def require(condition, message):

        if not condition:

            raise AssertionError(message)

    def execute(name, function):

        try:

            function()

            tests.append({
                "test": name,
                "passed": True
            })

            print("[PASS]", name)

        except Exception as error:

            tests.append({
                "test": name,
                "passed": False,
                "error": str(error)
            })

            print("[FAIL]", name, "-", error)

    # ------------------------------------------------------
    # Test 1: Window warming up
    # ------------------------------------------------------

    def test_warmup():

        window = ObservationWindow()

        result = window.calculate_features(60)

        require(
            result["status"]
            == "WINDOW_WARMING_UP",
            "Warm-up status incorrect."
        )

    execute(
        "Window warm-up handling",
        test_warmup
    )

    # ------------------------------------------------------
    # Test 2: No measurement coverage
    # ------------------------------------------------------

    def test_empty_window():

        window = ObservationWindow()

        result = window.calculate_features(300)

        require(
            result["status"]
            == "INSUFFICIENT_COVERAGE",
            "Empty window was accepted."
        )

    execute(
        "Empty observation window",
        test_empty_window
    )

    # ------------------------------------------------------
    # Test 3: Timestamp ordering
    # ------------------------------------------------------

    def test_timestamp_order():

        window = ObservationWindow()

        window.add_frame(1.0, True, "OPEN")

        try:

            window.add_frame(0.5, True, "OPEN")

        except ValueError:

            return

        raise AssertionError(
            "Out-of-order timestamp accepted."
        )

    execute(
        "Out-of-order timestamp rejection",
        test_timestamp_order
    )

    # ------------------------------------------------------
    # Test 4: Invalid measurements
    # ------------------------------------------------------

    def test_invalid_measurements():

        window = ObservationWindow(
            duration=1.0
        )

        for i in range(11):

            window.add_frame(
                i / 10,
                False,
                "UNKNOWN"
            )

        result = window.calculate_features(1.0)

        require(
            result["status"]
            == "INSUFFICIENT_COVERAGE",
            "Invalid measurements accepted."
        )

    execute(
        "Invalid measurement coverage",
        test_invalid_measurements
    )

    # ------------------------------------------------------
    # Test 5: Large frame gap
    # ------------------------------------------------------

    def test_large_gap():

        window = ObservationWindow(
            duration=1.0
        )

        window.add_frame(0.0, True, "OPEN")

        window.add_frame(1.0, True, "OPEN")

        result = window.calculate_features(1.0)

        require(
            result["status"]
            == "INSUFFICIENT_COVERAGE",
            "Large gap incorrectly counted."
        )

    execute(
        "Large frame-gap exclusion",
        test_large_gap
    )

    # ------------------------------------------------------
    # Test 6: Known-state coverage
    # ------------------------------------------------------

    def test_unknown_state():

        window = ObservationWindow(
            duration=1.0
        )

        for i in range(11):

            window.add_frame(
                i / 10,
                True,
                "UNKNOWN"
            )

        result = window.calculate_features(1.0)

        require(
            result["status"]
            == "INSUFFICIENT_COVERAGE",
            "Unknown eye states accepted."
        )

    execute(
        "Unknown-state coverage handling",
        test_unknown_state
    )

    # ------------------------------------------------------
    # Test 7: No blink candidates
    # ------------------------------------------------------

    def test_no_blinks():

        window = ObservationWindow(
            duration=1.0
        )

        for i in range(11):

            window.add_frame(
                i / 10,
                True,
                "OPEN"
            )

        result = window.calculate_features(1.0)

        require(
            result["status"]
            == "FEATURES_AVAILABLE",
            "Valid observation was rejected."
        )

        require(
            result["features"]["blink_duration"]
            is None,
            "Missing timing was treated as zero."
        )

        require(
            result["features"]["blink_rate"] == 0,
            "Incorrect zero blink rate."
        )

    execute(
        "Missing blink timing statistics",
        test_no_blinks
    )

    # ------------------------------------------------------
    # Test 8: Rolling window boundary
    # ------------------------------------------------------

    def test_rolling_window():

        window = ObservationWindow(
            duration=1.0
        )

        for i in range(21):

            window.add_frame(
                i / 10,
                True,
                "OPEN"
            )

        result = window.calculate_features(2.0)

        require(
            math.isclose(
                result["observation"][
                    "window_start"
                ],
                1.0
            ),
            "Incorrect rolling window start."
        )

        require(
            math.isclose(
                result["observation"][
                    "valid_observation_seconds"
                ],
                1.0
            ),
            "Incorrect rolling observation time."
        )

    execute(
        "Rolling window boundary",
        test_rolling_window
    )

    # ------------------------------------------------------
    # Test 9: PERCLOS calculation
    # ------------------------------------------------------

    def test_perclos():

        window = ObservationWindow(
            duration=1.0
        )

        for i in range(11):

            state = (
                "CLOSED"
                if i < 5
                else "OPEN"
            )

            window.add_frame(
                i / 10,
                True,
                state
            )

        result = window.calculate_features(1.0)

        require(
            math.isclose(
                result["features"]["perclos"],
                50.0,
                abs_tol=0.00001
            ),
            "Incorrect PERCLOS calculation."
        )

    execute(
        "PERCLOS time-based calculation",
        test_perclos
    )

    return tests


# ==========================================================
# 7. MAIN PROGRAM
# ==========================================================

def main():

    print("=" * 65)

    print("OBSERVATION WINDOW IMPLEMENTATION")

    print("=" * 65)

    print("Participant:", PARTICIPANT_ID)

    print("Mode: OFFLINE RECORDING REPLAY")

    print("Webcam required: No")

    print("Window duration:", WINDOW_DURATION)

    print("Planned update interval:", UPDATE_INTERVAL)

    baseline = load_personalized_baseline(
        PARTICIPANT_ID,
        verbose=False
    )

    print("\n[PASS] Personalized baseline loaded.")

    print("\n--- SYNTHETIC WINDOW TESTS ---")

    synthetic_tests = run_window_tests()

    session_reports = []

    for session in baseline["baseline"][
        "session_features"
    ]:

        session_id = session["session_id"]

        print("\n" + "=" * 65)

        print(
            "REPLAYING SESSION",
            session["session_number"]
        )

        print("Session ID:", session_id)

        print("=" * 65)

        result = replay_session(
            session_id,
            baseline
        )

        checks = verify_reproduction(
            result,
            session["features"]
        )

        observation = result["observation"]

        comparison = compare_parameters(
            current_features=result["features"],
            baseline=baseline,
            observation_duration_seconds=(
                baseline[
                    "reference_duration_seconds"
                ]
            ),
            valid_observation_seconds=(
                observation[
                    "valid_observation_seconds"
                ]
            ),
            known_state_seconds=(
                observation["known_state_seconds"]
            )
        )

        passed = all(
            check["passed"]
            for check in checks
        )

        print(
            "\nBlink candidates:",
            result["blink_candidates"]
        )

        print(
            "Valid time coverage:",
            round(
                observation[
                    "time_coverage_percent"
                ],
                4
            ),
            "%"
        )

        print(
            "Deviation comparison:",
            comparison["comparison_status"]
        )

        print(
            "Feature reproduction:",
            "PASS" if passed else "FAIL"
        )

        session_reports.append({
            "session_id": session_id,
            "passed": passed,
            "feature_checks": checks,
            "window_result": result,
            "deviation_comparison": comparison
        })

    # ------------------------------------------------------
    # Final verification
    # ------------------------------------------------------

    synthetic_passed = sum(
        test["passed"]
        for test in synthetic_tests
    )

    feature_checks = [

        check

        for session in session_reports

        for check in session["feature_checks"]
    ]

    feature_passed = sum(
        check["passed"]
        for check in feature_checks
    )

    all_passed = (
        synthetic_passed == len(synthetic_tests)
        and feature_passed == len(feature_checks)
        and all(
            session["deviation_comparison"][
                "comparison_status"
            ] == "COMPARISON_COMPLETED"

            for session in session_reports
        )
    )

    RESULTS.mkdir(
        parents=True,
        exist_ok=True
    )

    timestamp = datetime.now().strftime(
        "%Y%m%d_%H%M%S_%f"
    )

    report_path = (
        RESULTS
        / f"observation_window_tests_{PARTICIPANT_ID}_{timestamp}.json"
    )

    report = {
        "participant_id": PARTICIPANT_ID,
        "created_at": datetime.now().isoformat(),
        "window_duration_seconds": WINDOW_DURATION,
        "planned_update_interval_seconds": (
            UPDATE_INTERVAL
        ),
        "synthetic_tests": synthetic_tests,
        "session_reports": session_reports,
        "synthetic_tests_passed": synthetic_passed,
        "feature_checks_passed": feature_passed,
        "all_tests_passed": all_passed,
        "baseline_sha256": baseline[
            "baseline_sha256"
        ],
        "baseline_recordings_reused": True,
        "independent_validation": False,
        "live_monitoring_validated": False,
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

    print("OBSERVATION WINDOW TEST SUMMARY")

    print("=" * 65)

    print(
        "Synthetic tests passed:",
        f"{synthetic_passed}/{len(synthetic_tests)}"
    )

    print(
        "Feature reproduction checks:",
        f"{feature_passed}/{len(feature_checks)}"
    )

    print(
        "Baseline sessions replayed:",
        len(session_reports)
    )

    print(
        "Observation window:",
        WINDOW_DURATION,
        "seconds"
    )

    print(
        "Original baseline modified: No"
    )

    print(
        "Original recordings modified: No"
    )

    print(
        "Webcam used: No"
    )

    print(f"\nReport saved: {report_path}")

    if all_passed:

        print(
            "\nALL OBSERVATION WINDOW TESTS PASSED"
        )

        print(
            "\nNEXT STEP: Stage 17.5 - "
            "Multi-Parameter Decision Logic"
        )

    else:

        print(
            "\nOBSERVATION WINDOW VERIFICATION FAILED"
        )

        raise SystemExit(1)


if __name__ == "__main__":

    main()

#python -m py_compile src/41_observation_window.py
#python src/41_observation_window.py