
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

MINIMUM_SCALES = engine_module.MINIMUM_SCALES


# ==========================================================
# 2. HELPER FUNCTIONS
# ==========================================================

def file_hash(path):

    digest = hashlib.sha256()

    with open(path, "rb") as file:

        for block in iter(
            lambda: file.read(65536), b""
        ):

            digest.update(block)

    return digest.hexdigest()


def get_normal_features(baseline):

    return {
        name: values["mean"]

        for name, values in
        baseline["statistics"].items()
    }


def get_effective_scale(baseline, feature):

    return max(
        baseline["statistics"][feature][
            "standard_deviation"
        ],
        MINIMUM_SCALES[feature]
    )


def run_comparison(
    features,
    baseline,
    duration=300,
    valid_time=300,
    known_time=300
):

    return compare_parameters(
        current_features=features,
        baseline=baseline,
        observation_duration_seconds=duration,
        valid_observation_seconds=valid_time,
        known_state_seconds=known_time
    )


def get_classification(result, feature):

    return result["feature_results"][feature][
        "classification"
    ]


def require(condition, message):

    if not condition:

        raise AssertionError(message)


# ==========================================================
# 3. TEST EXECUTION FRAMEWORK
# ==========================================================

def execute_test(number, name, function):

    print("\n" + "-" * 65)

    print(f"TEST {number:02d}: {name}")

    try:

        details = function()

        result = {
            "test_number": number,
            "test_name": name,
            "passed": True,
            "details": details
        }

        print("[PASS]", name)

        print("Details:", details)

    except Exception as error:

        result = {
            "test_number": number,
            "test_name": name,
            "passed": False,
            "details": str(error)
        }

        print("[FAIL]", name)

        print("Reason:", error)

    return result


# ==========================================================
# 4. MAIN TEST SUITE
# ==========================================================

def main():

    print("=" * 65)

    print("PERSONALIZED DEVIATION ENGINE TESTING")

    print("=" * 65)

    print("Participant:", PARTICIPANT_ID)

    print("Mode: AUTOMATED OFFLINE TESTING")

    print("Webcam required: No\n")

    baseline = load_personalized_baseline(
        PARTICIPANT_ID,
        verbose=False
    )

    baseline_path = Path(
        baseline["baseline_path"]
    )

    original_hash = file_hash(baseline_path)

    profile_path = (
        baseline_path.parent / "profile.json"
    )

    original_profile_hash = file_hash(profile_path)

    print("[PASS] Personalized baseline loaded.")

    print("[PASS] Original file hashes recorded.")

    normal = get_normal_features(baseline)

    tests = []

    # ======================================================
    # TEST 1: EXACT BASELINE VALUES
    # ======================================================

    def test_exact_baseline():

        result = run_comparison(
            normal.copy(),
            baseline
        )

        require(
            result["comparison_status"]
            == "COMPARISON_COMPLETED",
            "Comparison did not complete."
        )

        require(
            result["summary"]["low_deviation"] == 7,
            "Expected seven low deviations."
        )

        require(
            result["summary"][
                "within_observed_count_range"
            ] == 1,
            "Unexpected closure count result."
        )

        require(
            result["summary"]["high_deviation"] == 0,
            "Unexpected high deviation."
        )

        return "All baseline values classified correctly."

    tests.append((
        "Exact baseline values",
        test_exact_baseline
    ))

    # ======================================================
    # TEST 2: SMALL DEVIATION
    # ======================================================

    def test_small_deviation():

        features = normal.copy()

        scale = get_effective_scale(
            baseline,
            "blink_duration"
        )

        features["blink_duration"] += scale

        result = run_comparison(
            features,
            baseline
        )

        require(
            get_classification(
                result, "blink_duration"
            ) == "LOW_DEVIATION",
            "Expected low deviation."
        )

        return "Adjusted score of 1 classified as low."

    tests.append((
        "Small deviation",
        test_small_deviation
    ))

    # ======================================================
    # TEST 3: MODERATE DEVIATION
    # ======================================================

    def test_moderate_deviation():

        features = normal.copy()

        scale = get_effective_scale(
            baseline,
            "blink_duration"
        )

        features["blink_duration"] += 2.5 * scale

        result = run_comparison(
            features,
            baseline
        )

        require(
            get_classification(
                result, "blink_duration"
            ) == "MODERATE_DEVIATION",
            "Expected moderate deviation."
        )

        return "Adjusted score of 2.5 classified as moderate."

    tests.append((
        "Moderate deviation",
        test_moderate_deviation
    ))

    # ======================================================
    # TEST 4: HIGH DEVIATION
    # ======================================================

    def test_high_deviation():

        features = normal.copy()

        scale = get_effective_scale(
            baseline,
            "blink_duration"
        )

        features["blink_duration"] += 4 * scale

        result = run_comparison(
            features,
            baseline
        )

        require(
            get_classification(
                result, "blink_duration"
            ) == "HIGH_DEVIATION",
            "Expected high deviation."
        )

        return "Adjusted score of 4 classified as high."

    tests.append((
        "High deviation",
        test_high_deviation
    ))

    # ======================================================
    # TEST 5: NEGATIVE DEVIATION
    # ======================================================

    def test_negative_deviation():

        features = normal.copy()

        scale = get_effective_scale(
            baseline,
            "blink_rate"
        )

        features["blink_rate"] -= 3.5 * scale

        result = run_comparison(
            features,
            baseline
        )

        feature = result["feature_results"][
            "blink_rate"
        ]

        require(
            feature["direction"] == "DECREASED",
            "Incorrect deviation direction."
        )

        require(
            feature["adjusted_z_score"] < 0,
            "Expected negative score."
        )

        require(
            feature["classification"]
            == "HIGH_DEVIATION",
            "Expected high deviation magnitude."
        )

        return "Negative deviation detected correctly."

    tests.append((
        "Negative deviation",
        test_negative_deviation
    ))

    # ======================================================
    # TEST 6: MULTIPLE HIGH DEVIATIONS
    # ======================================================

    def test_multiple_deviations():

        features = normal.copy()

        selected_features = [
            "blink_duration",
            "closed_eye_time",
            "blink_rate",
            "perclos"
        ]

        for name in selected_features:

            scale = get_effective_scale(
                baseline,
                name
            )

            features[name] += 4 * scale

        result = run_comparison(
            features,
            baseline
        )

        require(
            result["summary"]["high_deviation"] == 4,
            "Expected four high deviations."
        )

        return "Four high deviations detected."

    tests.append((
        "Multiple high deviations",
        test_multiple_deviations
    ))

    # ======================================================
    # TEST 7: ZERO LONG CLOSURES
    # ======================================================

    def test_zero_closures():

        features = normal.copy()

        features["long_closure_count"] = 0

        result = run_comparison(
            features,
            baseline
        )

        require(
            get_classification(
                result,
                "long_closure_count"
            ) == "WITHIN_OBSERVED_COUNT_RANGE",
            "Incorrect zero-closure result."
        )

        return "Zero closures handled correctly."

    tests.append((
        "Zero long closures",
        test_zero_closures
    ))

    # ======================================================
    # TEST 8: INCREASED LONG CLOSURES
    # ======================================================

    def test_increased_closures():

        features = normal.copy()

        features["long_closure_count"] = 2

        result = run_comparison(
            features,
            baseline
        )

        feature = result["feature_results"][
            "long_closure_count"
        ]

        require(
            feature["classification"]
            == "LONG_CLOSURE_INCREASE",
            "Closure increase was not detected."
        )

        require(
            feature["raw_z_score"] is None,
            "Unexpected division by zero."
        )

        require(
            feature["adjusted_z_score"] is None,
            "Unexpected adjusted score."
        )

        return "Count-based rule handled zero variance."

    tests.append((
        "Increased long closures",
        test_increased_closures
    ))

    # ======================================================
    # TEST 9: MISSING PARAMETER
    # ======================================================

    def test_missing_parameter():

        features = normal.copy()

        features.pop("blink_duration")

        result = run_comparison(
            features,
            baseline
        )

        require(
            result["comparison_status"]
            == "PARTIAL_COMPARISON",
            "Expected partial comparison."
        )

        require(
            get_classification(
                result,
                "blink_duration"
            ) == "INSUFFICIENT_DATA",
            "Missing parameter was not detected."
        )

        return "Missing data was not treated as normal."

    tests.append((
        "Missing parameter",
        test_missing_parameter
    ))

    # ======================================================
    # TESTS 10-14: INVALID MEASUREMENTS
    # ======================================================

    def check_invalid_measurement(feature, value):

        features = normal.copy()

        features[feature] = value

        result = run_comparison(
            features,
            baseline
        )

        require(
            get_classification(
                result,
                feature
            ) == "INSUFFICIENT_DATA",
            "Invalid measurement was accepted."
        )

        return f"Invalid {feature} measurement rejected."

    tests.append((
        "Negative measurement",
        lambda: check_invalid_measurement(
            "blink_duration", -0.1
        )
    ))

    tests.append((
        "NaN measurement",
        lambda: check_invalid_measurement(
            "blink_duration", float("nan")
        )
    ))

    tests.append((
        "Infinite measurement",
        lambda: check_invalid_measurement(
            "blink_rate", float("inf")
        )
    ))

    tests.append((
        "Invalid PERCLOS",
        lambda: check_invalid_measurement(
            "perclos", 120
        )
    ))

    tests.append((
        "Fractional closure count",
        lambda: check_invalid_measurement(
            "long_closure_count", 1.5
        )
    ))

    # ======================================================
    # TEST 15: INCOMPATIBLE WINDOW
    # ======================================================

    def test_incompatible_window():

        result = run_comparison(
            normal.copy(),
            baseline,
            duration=60,
            valid_time=60,
            known_time=60
        )

        require(
            result["comparison_status"]
            == "INCOMPATIBLE_OBSERVATION_WINDOW",
            "Incompatible window was accepted."
        )

        require(
            not result["feature_results"],
            "Unexpected feature comparison."
        )

        return "60-second window rejected correctly."

    tests.append((
        "Incompatible observation window",
        test_incompatible_window
    ))

    # ======================================================
    # TEST 16: INSUFFICIENT VALID TIME
    # ======================================================

    def test_insufficient_valid_time():

        result = run_comparison(
            normal.copy(),
            baseline,
            duration=300,
            valid_time=240,
            known_time=240
        )

        require(
            result["comparison_status"]
            == "INSUFFICIENT_COVERAGE",
            "Low valid coverage was accepted."
        )

        return "80 percent valid coverage rejected."

    tests.append((
        "Insufficient valid time coverage",
        test_insufficient_valid_time
    ))

    # ======================================================
    # TEST 17: INSUFFICIENT KNOWN STATE
    # ======================================================

    def test_insufficient_known_state():

        result = run_comparison(
            normal.copy(),
            baseline,
            duration=300,
            valid_time=295,
            known_time=250
        )

        require(
            result["comparison_status"]
            == "INSUFFICIENT_COVERAGE",
            "Low known-state coverage was accepted."
        )

        return "Insufficient known eye-state time rejected."

    tests.append((
        "Insufficient known-state coverage",
        test_insufficient_known_state
    ))

    # ======================================================
    # TEST 18: INVALID TIME RELATIONSHIP
    # ======================================================

    def test_invalid_time_relationship():

        result = run_comparison(
            normal.copy(),
            baseline,
            duration=300,
            valid_time=280,
            known_time=290
        )

        require(
            result["comparison_status"]
            == "INVALID_OBSERVATION_TIME",
            "Invalid observation time was accepted."
        )

        return "Known-state time cannot exceed valid time."

    tests.append((
        "Invalid observation time relationship",
        test_invalid_time_relationship
    ))

    # ======================================================
    # TEST 19: MINIMUM-SCALE PROTECTION
    # ======================================================

    def test_minimum_scale():

        features = normal.copy()

        features["eye_closing_time"] = 0.025

        result = run_comparison(
            features,
            baseline
        )

        feature = result["feature_results"][
            "eye_closing_time"
        ]

        require(
            abs(feature["raw_z_score"]) > 3,
            "Expected large raw Z-score."
        )

        require(
            abs(feature["adjusted_z_score"]) < 2,
            "Minimum-scale protection failed."
        )

        require(
            feature["classification"]
            == "LOW_DEVIATION",
            "Incorrect adjusted classification."
        )

        require(
            math.isclose(
                feature["effective_scale"],
                0.0333,
                rel_tol=0,
                abs_tol=0.00000001
            ),
            "Incorrect effective scale."
        )

        return {
            "raw_z_score": feature["raw_z_score"],
            "adjusted_z_score": (
                feature["adjusted_z_score"]
            ),
            "effective_scale": (
                feature["effective_scale"]
            )
        }

    tests.append((
        "Minimum-scale protection",
        test_minimum_scale
    ))

    # ======================================================
    # TEST 20: BASELINE INTEGRITY
    # ======================================================

    def test_baseline_integrity():

        require(
            file_hash(baseline_path) == original_hash,
            "Original baseline file was modified."
        )

        require(
            file_hash(profile_path)
            == original_profile_hash,
            "Participant profile was modified."
        )

        return "Baseline and profile remain unchanged."

    tests.append((
        "Original baseline integrity",
        test_baseline_integrity
    ))

    # ======================================================
    # 5. EXECUTE ALL TESTS
    # ======================================================

    test_results = []

    for number, (name, function) in enumerate(
        tests,
        start=1
    ):

        result = execute_test(
            number,
            name,
            function
        )

        test_results.append(result)

    total_tests = len(test_results)

    passed_tests = sum(
        result["passed"]
        for result in test_results
    )

    failed_tests = total_tests - passed_tests

    pass_percentage = (
        passed_tests / total_tests * 100
    )

    # ======================================================
    # 6. SAVE TEST REPORT
    # ======================================================

    RESULTS.mkdir(
        parents=True,
        exist_ok=True
    )

    timestamp = datetime.now().strftime(
        "%Y%m%d_%H%M%S_%f"
    )

    report_path = (
        RESULTS
        / f"deviation_engine_tests_{PARTICIPANT_ID}_{timestamp}.json"
    )

    report = {
        "participant_id": PARTICIPANT_ID,
        "created_at": datetime.now().isoformat(),
        "test_type": "AUTOMATED_OFFLINE_TESTING",
        "baseline_sha256": original_hash,
        "total_tests": total_tests,
        "passed_tests": passed_tests,
        "failed_tests": failed_tests,
        "pass_percentage": pass_percentage,
        "all_tests_passed": failed_tests == 0,
        "test_results": test_results,
        "synthetic_measurements_used": True,
        "actual_drowsiness_validation": False,
        "thresholds_validated": False,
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

    # ======================================================
    # 7. FINAL SUMMARY
    # ======================================================

    print("\n" + "=" * 65)

    print("DEVIATION ENGINE TEST SUMMARY")

    print("=" * 65)

    print("Total tests:", total_tests)

    print("Passed tests:", passed_tests)

    print("Failed tests:", failed_tests)

    print(f"Pass percentage: {pass_percentage:.2f}%")

    print("\n--- INDIVIDUAL RESULTS ---")

    for result in test_results:

        status = (
            "PASS" if result["passed"] else "FAIL"
        )

        print(
            f"Test {result['test_number']:02d}: "
            f"{status} - {result['test_name']}"
        )

    print(f"\nTest report saved: {report_path}")

    if failed_tests == 0:

        print("\nALL DEVIATION ENGINE TESTS PASSED")

        print("Original baseline modified: No")

        print("Participant profile modified: No")

        print("Actual drowsiness validated: No")

        print(
            "\nNEXT STEP: Stage 17.4 - "
            "Observation Window Implementation"
        )

    else:

        print("\nONE OR MORE TESTS FAILED")

        print(
            "Resolve failed tests before proceeding."
        )

        raise SystemExit(1)


if __name__ == "__main__":

    main()
#python -m py_compile src/40_deviation_engine_testing.py
#python src/40_deviation_engine_testing.py