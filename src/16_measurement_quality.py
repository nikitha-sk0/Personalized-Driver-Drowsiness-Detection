
import math
import json

from pathlib import Path


# ==========================================
# 1. CONFIGURATION
# ==========================================

MAX_FRAME_GAP = 0.20
MINIMUM_COVERAGE = 0.80


# ==========================================
# 2. MEASUREMENT QUALITY MONITOR
# ==========================================

class MeasurementQuality:

    def __init__(self):

        self.total_frames = 0
        self.valid_frames = 0
        self.invalid_frames = 0

        self.valid_time = 0.0
        self.missing_time = 0.0

        self.previous_time = None
        self.previous_valid = False

        self.missing_intervals = 0
        self.large_gaps = 0

    def update(self, timestamp, valid):

        timestamp = float(timestamp)

        if not math.isfinite(timestamp):
            raise ValueError("Invalid timestamp.")

        if self.previous_time is not None:

            gap = timestamp - self.previous_time

            if gap <= 0:
                raise ValueError(
                    "Timestamps must increase."
                )

        self.total_frames += 1

        if valid:
            self.valid_frames += 1
        else:
            self.invalid_frames += 1

        if self.previous_time is not None:

            if gap > MAX_FRAME_GAP:

                self.missing_time += gap
                self.missing_intervals += 1
                self.large_gaps += 1

            elif valid and self.previous_valid:

                self.valid_time += gap

            else:

                self.missing_time += gap
                self.missing_intervals += 1

        self.previous_time = timestamp
        self.previous_valid = bool(valid)

    def summary(self):

        total_time = (
            self.valid_time
            + self.missing_time
        )

        frame_coverage = (

            self.valid_frames / self.total_frames

            if self.total_frames > 0

            else 0.0

        )

        time_coverage = (

            self.valid_time / total_time

            if total_time > 0

            else 0.0

        )

        quality = (

            "ACCEPTABLE"

            if total_time > 0
            and time_coverage >= MINIMUM_COVERAGE

            else "INSUFFICIENT_DATA"

        )

        return {

            "total_frames": self.total_frames,

            "valid_frames": self.valid_frames,

            "invalid_frames": self.invalid_frames,

            "total_observation_time":
                round(total_time, 6),

            "valid_observation_time":
                round(self.valid_time, 6),

            "missing_observation_time":
                round(self.missing_time, 6),

            "frame_coverage_percent":
                round(frame_coverage * 100, 2),

            "time_coverage_percent":
                round(time_coverage * 100, 2),

            "missing_intervals":
                self.missing_intervals,

            "large_gaps":
                self.large_gaps,

            "measurement_quality":
                quality

        }


# ==========================================
# 3. CONTROLLED SOFTWARE TESTS
# ==========================================

def run_test(name, measurements):

    monitor = MeasurementQuality()

    for timestamp, valid in measurements:

        monitor.update(timestamp, valid)

    result = monitor.summary()

    print(f"\n--- {name} ---")

    for key, value in result.items():

        print(f"{key}: {value}")

    return result


# ==========================================
# 4. EXECUTE VALIDATION TESTS
# ==========================================

if __name__ == "__main__":

    print("Measurement Quality Testing")

    # Test 1: All measurements valid

    test1 = run_test(

        "TEST 1: All valid measurements",

        [
            (0.00, True),
            (0.04, True),
            (0.08, True),
            (0.12, True),
            (0.16, True)
        ]

    )

    assert test1["time_coverage_percent"] == 100.0


    # Test 2: Missing measurement

    test2 = run_test(

        "TEST 2: Missing measurement",

        [
            (0.00, True),
            (0.04, True),
            (0.08, False),
            (0.12, True),
            (0.16, True)
        ]

    )

    assert test2["time_coverage_percent"] == 50.0

    assert test2["invalid_frames"] == 1


    # Test 3: Excessive timestamp gap

    test3 = run_test(

        "TEST 3: Large timestamp gap",

        [
            (0.00, True),
            (0.04, True),
            (0.50, True),
            (0.54, True)
        ]

    )

    assert test3["large_gaps"] == 1

    assert math.isclose(

        test3["valid_observation_time"],

        0.08,

        abs_tol=0.000001

    )


    # Test 4: No valid measurements

    test4 = run_test(

        "TEST 4: No valid measurements",

        [
            (0.00, False),
            (0.04, False),
            (0.08, False),
            (0.12, False)
        ]

    )

    assert test4["valid_observation_time"] == 0

    assert (

        test4["measurement_quality"]

        == "INSUFFICIENT_DATA"

    )


    # ======================================
    # 5. SAVE TEST RESULTS
    # ======================================

    project_path = (
        Path(__file__).resolve().parent.parent
    )

    results_path = project_path / "results"

    results_path.mkdir(
        parents=True,
        exist_ok=True
    )

    output_path = (

        results_path

        / "measurement_quality_tests.json"

    )

    results = {

        "all_valid": test1,

        "missing_measurement": test2,

        "large_gap": test3,

        "all_invalid": test4

    }

    with open(

        output_path,

        "w",

        encoding="utf-8"

    ) as file:

        json.dump(
            results,
            file,
            indent=4
        )

    print("\nAll four validation tests passed!")

    print("Results saved to:")

    print(output_path)

    print("\nMeasurement quality module ready!")
#Get-Item src/16_measurement_quality.py | Select-Object Name, Length
#python -u src/16_measurement_quality.py