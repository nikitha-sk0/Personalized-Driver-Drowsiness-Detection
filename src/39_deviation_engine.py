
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

baseline_module = importlib.import_module(
    "38_baseline_loading"
)

load_personalized_baseline = (
    baseline_module.load_personalized_baseline
)

MODERATE_THRESHOLD = 2.0
HIGH_THRESHOLD = 3.0


# ==========================================================
# 2. PROVISIONAL MINIMUM DEVIATION SCALES
# ==========================================================

MINIMUM_SCALES = {

    "blink_duration": 0.0333,

    "eye_closing_time": 0.0333,

    "eye_reopening_time": 0.0333,

    "closed_eye_time": 0.0333,

    "blink_rate": 1.0,

    "blink_variability": 0.0333,

    "perclos": 0.5
}


# ==========================================================
# 3. FEATURE CLASSIFICATION
# ==========================================================

def classify_deviation(score):

    magnitude = abs(score)

    if magnitude >= HIGH_THRESHOLD:

        return "HIGH_DEVIATION"

    elif magnitude >= MODERATE_THRESHOLD:

        return "MODERATE_DEVIATION"

    else:

        return "LOW_DEVIATION"


# ==========================================================
# 4. VALIDATE CURRENT FEATURE VALUE
# ==========================================================

def validate_current_value(feature_name, value):

    if value is None:

        return False

    if isinstance(value, bool):

        return False

    if not isinstance(value, (int, float)):

        return False

    if not math.isfinite(value):

        return False

    if value < 0:

        return False

    if feature_name == "perclos":

        if value > 100:

            return False

    if feature_name == "long_closure_count":

        if not float(value).is_integer():

            return False

    return True


# ==========================================================
# 5. CALCULATE INDIVIDUAL PARAMETER DEVIATION
# ==========================================================

def calculate_feature_deviation(
    feature_name,
    current_value,
    baseline_data
):

    mean = baseline_data["mean"]

    std = baseline_data["standard_deviation"]

    result = {
        "parameter": feature_name,
        "unit": baseline_data["unit"],
        "baseline_mean": mean,
        "baseline_standard_deviation": std,
        "current_value": None,
        "difference": None,
        "absolute_difference": None,
        "percentage_change": None,
        "raw_z_score": None,
        "adjusted_z_score": None,
        "effective_scale": None,
        "direction": None,
        "classification": None,
        "method": None
    }

    # ------------------------------------------------------
    # Handle missing or invalid measurements
    # ------------------------------------------------------

    if not validate_current_value(
        feature_name,
        current_value
    ):

        result["classification"] = "INSUFFICIENT_DATA"

        result["method"] = "UNAVAILABLE_MEASUREMENT"

        return result

    result["current_value"] = current_value

    difference = current_value - mean

    result["difference"] = difference

    result["absolute_difference"] = abs(difference)

    # ------------------------------------------------------
    # Determine direction of change
    # ------------------------------------------------------

    if math.isclose(
        difference,
        0,
        abs_tol=0.000000001,
        rel_tol=0
    ):

        result["direction"] = "UNCHANGED"

    elif difference > 0:

        result["direction"] = "INCREASED"

    else:

        result["direction"] = "DECREASED"

    # ------------------------------------------------------
    # Calculate percentage change
    # ------------------------------------------------------

    if mean > 0:

        result["percentage_change"] = (
            difference / mean * 100
        )

    # ------------------------------------------------------
    # Special handling for long closure count
    # ------------------------------------------------------

    if feature_name == "long_closure_count":

        result["method"] = "COUNT_BASED_RULE"

        if current_value > baseline_data["maximum"]:

            result["classification"] = (
                "LONG_CLOSURE_INCREASE"
            )

        else:

            result["classification"] = (
                "WITHIN_OBSERVED_COUNT_RANGE"
            )

        return result

    # ------------------------------------------------------
    # Calculate standard Z-score
    # ------------------------------------------------------

    if std > 0:

        result["raw_z_score"] = difference / std

    # ------------------------------------------------------
    # Calculate adjusted deviation score
    # ------------------------------------------------------

    minimum_scale = MINIMUM_SCALES[feature_name]

    effective_scale = max(
        std,
        minimum_scale
    )

    adjusted_score = (
        difference / effective_scale
    )

    result["effective_scale"] = effective_scale

    result["adjusted_z_score"] = adjusted_score

    result["classification"] = classify_deviation(
        adjusted_score
    )

    result["method"] = "ADJUSTED_DEVIATION_SCORE"

    return result


# ==========================================================
# 6. COMPARE ALL EIGHT PARAMETERS
# ==========================================================

def compare_parameters(
    current_features,
    baseline,
    observation_duration_seconds,
    valid_observation_seconds,
    known_state_seconds
):

    reference_duration = (
        baseline["reference_duration_seconds"]
    )

    minimum_coverage = (
        baseline["profile"][
            "minimum_time_coverage_percent"
        ]
    )

    # ------------------------------------------------------
    # Verify comparable observation duration
    # ------------------------------------------------------

    if not math.isclose(
        observation_duration_seconds,
        reference_duration,
        abs_tol=0.01,
        rel_tol=0
    ):

        return {
            "comparison_status": (
                "INCOMPATIBLE_OBSERVATION_WINDOW"
            ),
            "reference_duration_seconds": (
                reference_duration
            ),
            "current_duration_seconds": (
                observation_duration_seconds
            ),
            "feature_results": {}
        }

    # ------------------------------------------------------
    # Verify observation coverage
    # ------------------------------------------------------

    if not (
        0 <= known_state_seconds
        <= valid_observation_seconds
        <= observation_duration_seconds
    ):

        return {
            "comparison_status": "INVALID_OBSERVATION_TIME",
            "feature_results": {}
        }

    time_coverage = (
        valid_observation_seconds
        / observation_duration_seconds
        * 100
    )

    known_state_coverage = (
        known_state_seconds
        / observation_duration_seconds
        * 100
    )

    if (
        time_coverage < minimum_coverage
        or known_state_coverage < minimum_coverage
    ):

        return {
            "comparison_status": "INSUFFICIENT_COVERAGE",
            "time_coverage_percent": time_coverage,
            "known_state_coverage_percent": (
                known_state_coverage
            ),
            "feature_results": {}
        }

    # ------------------------------------------------------
    # Compare individual features
    # ------------------------------------------------------

    feature_results = {}

    for name, baseline_data in (
        baseline["statistics"].items()
    ):

        current_value = current_features.get(name)

        result = calculate_feature_deviation(
            name,
            current_value,
            baseline_data
        )

        feature_results[name] = result

    # ------------------------------------------------------
    # Count deviation classifications
    # ------------------------------------------------------

    summary = {
        "low_deviation": 0,
        "moderate_deviation": 0,
        "high_deviation": 0,
        "long_closure_increase": 0,
        "within_observed_count_range": 0,
        "insufficient_data": 0
    }

    for result in feature_results.values():

        classification = (
            result["classification"].lower()
        )

        summary[classification] += 1

    comparison_status = (
        "PARTIAL_COMPARISON"
        if summary["insufficient_data"] > 0
        else "COMPARISON_COMPLETED"
    )

    return {
        "participant_id": baseline["participant_id"],
        "comparison_status": comparison_status,
        "reference_duration_seconds": (
            reference_duration
        ),
        "current_duration_seconds": (
            observation_duration_seconds
        ),
        "valid_observation_seconds": (
            valid_observation_seconds
        ),
        "known_state_seconds": known_state_seconds,
        "time_coverage_percent": time_coverage,
        "known_state_coverage_percent": (
            known_state_coverage
        ),
        "feature_results": feature_results,
        "summary": summary,
        "drowsiness_confirmed": False,
        "alert_triggered": False
    }


# ==========================================================
# 7. DISPLAY COMPARISON RESULTS
# ==========================================================

def format_number(value):

    if value is None:

        return "N/A"

    return f"{value:.6f}"


def display_results(comparison):

    print("\n" + "=" * 100)

    print("PERSONALIZED DEVIATION RESULTS")

    print("=" * 100)

    print(
        "Comparison status:",
        comparison["comparison_status"]
    )

    if not comparison["feature_results"]:

        print("No feature comparison performed.")

        return

    print(
        f"{'Parameter':24s}"
        f"{'Baseline':>12s}"
        f"{'Current':>12s}"
        f"{'Raw Z':>12s}"
        f"{'Adjusted Z':>12s}"
        f"{'Classification':>30s}"
    )

    print("-" * 102)

    for name, result in (
        comparison["feature_results"].items()
    ):

        print(
            f"{name:24s}"
            f"{format_number(result['baseline_mean']):>12s}"
            f"{format_number(result['current_value']):>12s}"
            f"{format_number(result['raw_z_score']):>12s}"
            f"{format_number(result['adjusted_z_score']):>12s}"
            f"{result['classification']:>30s}"
        )

    print("-" * 102)

    print("\n--- DEVIATION SUMMARY ---")

    for name, count in comparison["summary"].items():

        print(f"{name:32s}: {count}")

    print("\nDrowsiness confirmed: No")

    print("Alert triggered: No")


# ==========================================================
# 8. SAVE SIMULATION RESULTS
# ==========================================================

def save_report(report):

    RESULTS.mkdir(
        parents=True,
        exist_ok=True
    )

    timestamp = datetime.now().strftime(
        "%Y%m%d_%H%M%S_%f"
    )

    report_path = (
        RESULTS
        / f"deviation_engine_demo_{PARTICIPANT_ID}_{timestamp}.json"
    )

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

    return report_path


# ==========================================================
# 9. MAIN PROGRAM
# ==========================================================

def main():

    print("=" * 65)

    print("PERSONALIZED DEVIATION CALCULATION ENGINE")

    print("=" * 65)

    print("Participant:", PARTICIPANT_ID)

    print("Mode: OFFLINE SIMULATION")

    print("Webcam required: No\n")

    # ------------------------------------------------------
    # Load verified personalized baseline
    # ------------------------------------------------------

    baseline = load_personalized_baseline(
        PARTICIPANT_ID,
        verbose=False
    )

    print("[PASS] Personalized baseline loaded.")

    print("[PASS] Eight reference parameters available.")

    print("[PASS] Baseline configuration verified.")

    # ------------------------------------------------------
    # Simulated current measurements
    # ------------------------------------------------------

    current_features = {

        "blink_duration": 0.250,

        "eye_closing_time": 0.025,

        "eye_reopening_time": 0.035,

        "closed_eye_time": 0.190,

        "long_closure_count": 2,

        "blink_rate": 18.0,

        "blink_variability": 0.120,

        "perclos": 8.0
    }

    print("\nSimulated observation duration: 300 seconds")

    print("Simulated valid observation: 300 seconds")

    # ------------------------------------------------------
    # Calculate deviations
    # ------------------------------------------------------

    comparison = compare_parameters(
        current_features=current_features,
        baseline=baseline,
        observation_duration_seconds=300,
        valid_observation_seconds=300,
        known_state_seconds=300
    )

    display_results(comparison)

    # ------------------------------------------------------
    # Save report
    # ------------------------------------------------------

    report = {
        "participant_id": PARTICIPANT_ID,
        "created_at": datetime.now().isoformat(),
        "mode": "OFFLINE_SIMULATION",
        "measurements_are_simulated": True,
        "baseline_sha256": baseline["baseline_sha256"],
        "minimum_scales": MINIMUM_SCALES,
        "moderate_threshold": MODERATE_THRESHOLD,
        "high_threshold": HIGH_THRESHOLD,
        "thresholds_validated": False,
        "comparison": comparison,
        "clinical_validation": False,
        "driving_validation": False
    }

    report_path = save_report(report)

    print("\n" + "=" * 65)

    print("DEVIATION ENGINE DEMONSTRATION COMPLETED")

    print("=" * 65)

    print("Parameters compared:", len(
        comparison["feature_results"]
    ))

    print("Zero-variance handling: Implemented")

    print("Minimum deviation scales: Implemented")

    print("Missing-data handling: Implemented")

    print("Observation window checking: Implemented")

    print("Measurement coverage checking: Implemented")

    print("Original baseline modified: No")

    print("Participant profile modified: No")

    print("Actual participant measurements collected: No")

    print(f"\nReport saved: {report_path}")

    print("\nNEXT STEP: Stage 17.3 - Deviation Logic Testing")


if __name__ == "__main__":

    main()

#python -m py_compile src/39_deviation_engine.py
#python src/39_deviation_engine.py