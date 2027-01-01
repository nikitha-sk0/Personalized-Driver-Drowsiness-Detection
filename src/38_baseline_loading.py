
import json
import math
import statistics
import hashlib
from pathlib import Path
from datetime import datetime


# ==========================================================
# 1. PROJECT CONFIGURATION
# ==========================================================

PROJECT = Path(__file__).resolve().parents[1]

BASELINE = PROJECT / "baseline"
RESULTS = PROJECT / "results"

PARTICIPANT_ID = "P001"

EXPECTED_FEATURES = {
    "blink_duration": "seconds",
    "eye_closing_time": "seconds",
    "eye_reopening_time": "seconds",
    "closed_eye_time": "seconds",
    "long_closure_count": "count",
    "blink_rate": "blinks/minute",
    "blink_variability": "seconds",
    "perclos": "percent"
}

TOLERANCE = 0.00000001


# ==========================================================
# 2. HELPER FUNCTIONS
# ==========================================================

def load_json(path):

    if not path.is_file():

        raise FileNotFoundError(
            f"File not found: {path}"
        )

    with open(path, "r", encoding="utf-8") as file:

        return json.load(file)


def require(condition, message):

    if not condition:

        raise ValueError(message)


def approximately_equal(a, b):

    return math.isclose(
        float(a),
        float(b),
        rel_tol=0,
        abs_tol=TOLERANCE
    )


def file_hash(path):

    digest = hashlib.sha256()

    with open(path, "rb") as file:

        for block in iter(
            lambda: file.read(65536), b""
        ):

            digest.update(block)

    return digest.hexdigest()


def save_json(path, data):

    temporary_path = path.with_suffix(".tmp")

    with open(
        temporary_path,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            data,
            file,
            indent=4,
            allow_nan=False
        )

    temporary_path.replace(path)


# ==========================================================
# 3. VALIDATE INDIVIDUAL FEATURE STATISTICS
# ==========================================================

def validate_feature(
    feature_name,
    feature_data,
    expected_unit,
    expected_session_count
):

    required_fields = [
        "unit",
        "mean",
        "standard_deviation",
        "median",
        "minimum",
        "maximum",
        "session_values",
        "sample_count",
        "zero_variance"
    ]

    for field in required_fields:

        require(
            field in feature_data,
            f"{feature_name}: Missing field {field}"
        )

    require(
        feature_data["unit"] == expected_unit,
        f"{feature_name}: Incorrect measurement unit."
    )

    values = feature_data["session_values"]

    require(
        len(values) == expected_session_count,
        f"{feature_name}: Incorrect session value count."
    )

    require(
        feature_data["sample_count"]
        == expected_session_count,
        f"{feature_name}: Incorrect sample count."
    )

    require(
        all(
            isinstance(value, (int, float))
            and not isinstance(value, bool)
            and math.isfinite(value)
            and value >= 0

            for value in values
        ),
        f"{feature_name}: Invalid session values."
    )

    # Independently recalculate the statistics.

    recalculated = {
        "mean": statistics.mean(values),
        "standard_deviation": statistics.stdev(values),
        "median": statistics.median(values),
        "minimum": min(values),
        "maximum": max(values)
    }

    for key, expected_value in recalculated.items():

        require(
            approximately_equal(
                feature_data[key],
                expected_value
            ),
            f"{feature_name}: {key} mismatch."
        )

    require(
        feature_data["zero_variance"]
        == (recalculated["standard_deviation"] == 0),
        f"{feature_name}: Incorrect zero-variance flag."
    )

    # Feature-specific checks.

    if feature_name == "perclos":

        require(
            all(0 <= value <= 100 for value in values),
            "PERCLOS must be between 0 and 100."
        )

    if feature_name == "long_closure_count":

        require(
            all(float(value).is_integer() for value in values),
            "Long closure counts must be whole numbers."
        )

    return True


# ==========================================================
# 4. REUSABLE PERSONALIZED BASELINE LOADER
# ==========================================================

def load_personalized_baseline(
    participant_id=PARTICIPANT_ID,
    verbose=True
):

    profile_dir = (
        BASELINE / "profiles" / participant_id
    )

    profile_path = profile_dir / "profile.json"

    profile = load_json(profile_path)

    # ------------------------------------------------------
    # Verify participant profile
    # ------------------------------------------------------

    require(
        profile["participant_id"] == participant_id,
        "Participant identity mismatch."
    )

    require(
        profile["consent_confirmed"] is True,
        "Participant consent not confirmed."
    )

    require(
        profile["baseline_status"]
        == "GENERATED_PROVISIONAL",
        "Personalized baseline is not ready."
    )

    require(
        profile["completed_sessions"]
        == profile["required_sessions"],
        "Required baseline sessions are incomplete."
    )

    require(
        profile["completed_sessions"] >= 2,
        "Insufficient baseline sessions."
    )

    require(
        profile.get("baseline_file") is not None,
        "Baseline file is not linked."
    )

    baseline_path = (
        PROJECT / profile["baseline_file"]
    ).resolve()

    require(
        baseline_path.parent == profile_dir.resolve(),
        "Baseline file is outside the participant folder."
    )

    baseline = load_json(baseline_path)

    if verbose:

        print("[PASS] Participant profile loaded.")
        print("[PASS] Personalized baseline loaded.")

    # ------------------------------------------------------
    # Verify baseline identity
    # ------------------------------------------------------

    require(
        baseline["participant_id"] == participant_id,
        "Baseline participant mismatch."
    )

    require(
        baseline["baseline_status"] == "PROVISIONAL",
        "Unexpected baseline status."
    )

    require(
        baseline["baseline_version"] == "1.0",
        "Unsupported baseline version."
    )

    require(
        baseline["calibration_session_id"]
        == profile["calibration_session_id"],
        "Calibration identity mismatch."
    )

    require(
        baseline["session_ids"] == profile["session_ids"],
        "Accepted session IDs do not match."
    )

    require(
        len(set(baseline["session_ids"]))
        == baseline["session_count"],
        "Duplicate or inconsistent session IDs."
    )

    require(
        baseline["session_count"]
        == profile["completed_sessions"],
        "Accepted session count mismatch."
    )

    require(
        baseline["session_duration_seconds"]
        == profile["session_duration_seconds"],
        "Baseline observation duration mismatch."
    )

    if verbose:

        print("[PASS] Participant identity verified.")
        print("[PASS] Accepted baseline sessions verified.")

    # ------------------------------------------------------
    # Verify quality report and calibration
    # ------------------------------------------------------

    require(
        baseline["quality_report"]
        == profile["baseline_quality_report"],
        "Quality report reference mismatch."
    )

    quality_path = (
        PROJECT / baseline["quality_report"]
    )

    quality_report = load_json(quality_path)

    require(
        quality_report["participant_id"] == participant_id,
        "Quality report participant mismatch."
    )

    require(
        quality_report["session_ids"]
        == baseline["session_ids"],
        "Quality report session mismatch."
    )

    require(
        quality_report["all_technical_checks_passed"]
        is True,
        "Technical verification incomplete."
    )

    require(
        quality_report["baseline_sessions_accepted"]
        is True,
        "Baseline sessions not formally accepted."
    )

    require(
        quality_report["protocol_confirmed"] is True,
        "Recording protocol not confirmed."
    )

    calibration_path = (
        BASELINE
        / Path(profile["calibration_file"]).name
    )

    require(
        file_hash(calibration_path)
        == quality_report["original_calibration_sha256"],
        "Original calibration file has changed."
    )

    if verbose:

        print("[PASS] Quality verification report checked.")
        print("[PASS] Original calibration integrity verified.")

    # ------------------------------------------------------
    # Verify active recording configuration
    # ------------------------------------------------------

    configuration = baseline["configuration"]

    require(
        configuration == profile["baseline_configuration"],
        "Baseline configuration mismatch."
    )

    require(
        configuration["configuration"] == "higher",
        "Unexpected EAR configuration."
    )

    open_threshold = float(
        configuration["open_threshold"]
    )

    closed_threshold = float(
        configuration["closed_threshold"]
    )

    require(
        math.isfinite(open_threshold)
        and math.isfinite(closed_threshold)
        and 0 < closed_threshold < open_threshold,
        "Invalid EAR threshold ordering."
    )

    require(
        configuration["max_transition_seconds"] > 0,
        "Invalid transition timeout."
    )

    require(
        configuration["max_frame_gap_seconds"] > 0,
        "Invalid frame-gap limit."
    )

    require(
        configuration["detector_version"]
        == "33_corrected_blink_detector",
        "Unsupported blink detector version."
    )

    require(
        configuration["measurement_method"]
        == "MediaPipe EAR",
        "Unexpected measurement method."
    )

    require(
        configuration["camera_backend"] == "DSHOW",
        "Unexpected camera backend."
    )

    if verbose:

        print("[PASS] Active EAR thresholds verified.")
        print("[PASS] Detector configuration verified.")

    # ------------------------------------------------------
    # Verify all eight parameters
    # ------------------------------------------------------

    baseline_statistics = baseline["baseline_statistics"]

    require(
        set(baseline_statistics)
        == set(EXPECTED_FEATURES),
        "Missing or unexpected baseline parameters."
    )

    require(
        baseline["feature_count"] == len(EXPECTED_FEATURES),
        "Incorrect feature count."
    )

    require(
        profile["baseline_feature_count"]
        == len(EXPECTED_FEATURES),
        "Profile feature count mismatch."
    )

    session_features = baseline["session_features"]

    require(
        len(session_features)
        == baseline["session_count"],
        "Session feature count mismatch."
    )

    require(
        [
            session["session_id"]
            for session in session_features
        ] == baseline["session_ids"],
        "Session feature identity mismatch."
    )

    for feature_name, unit in EXPECTED_FEATURES.items():

        feature_data = baseline_statistics[feature_name]

        validate_feature(
            feature_name,
            feature_data,
            unit,
            baseline["session_count"]
        )

        # Check statistics against individual sessions.

        source_values = [

            session["features"][feature_name]

            for session in session_features
        ]

        require(
            all(
                approximately_equal(a, b)

                for a, b in zip(
                    source_values,
                    feature_data["session_values"]
                )
            ),
            f"{feature_name}: Session feature mismatch."
        )

        if verbose:

            print(
                f"[PASS] {feature_name} statistics verified."
            )

    # ------------------------------------------------------
    # Verify zero-variance parameters
    # ------------------------------------------------------

    zero_variance_features = [

        name

        for name, data in baseline_statistics.items()

        if data["zero_variance"]
    ]

    require(
        set(zero_variance_features)
        == set(baseline["zero_variance_features"]),
        "Zero-variance feature list mismatch."
    )

    if verbose:

        print("[PASS] Zero-variance parameters identified.")

    # ------------------------------------------------------
    # Return reusable baseline information
    # ------------------------------------------------------

    return {
        "participant_id": participant_id,
        "profile": profile,
        "baseline": baseline,
        "statistics": baseline_statistics,
        "configuration": configuration,
        "baseline_path": str(baseline_path),
        "baseline_sha256": file_hash(baseline_path),
        "zero_variance_features": zero_variance_features,
        "reference_duration_seconds": (
            baseline["session_duration_seconds"]
        )
    }


# ==========================================================
# 5. DISPLAY BASELINE REFERENCE VALUES
# ==========================================================

def display_baseline(data):

    print("\n" + "=" * 75)
    print("PERSONALIZED BASELINE REFERENCE VALUES")
    print("=" * 75)

    print(
        f"{'Parameter':25s}"
        f"{'Mean':>13s}"
        f"{'Std Dev':>13s}"
        f"{'Unit':>20s}"
    )

    print("-" * 75)

    for name, values in data["statistics"].items():

        print(
            f"{name:25s}"
            f"{values['mean']:13.6f}"
            f"{values['standard_deviation']:13.6f}"
            f"{values['unit']:>20s}"
        )

    print("-" * 75)

    print(
        "\nReference observation duration:",
        data["reference_duration_seconds"],
        "seconds"
    )

    print(
        "Zero-variance features:",
        data["zero_variance_features"]
    )

    print("\n--- ACTIVE DETECTOR CONFIGURATION ---")

    configuration = data["configuration"]

    print(
        "Open threshold:",
        configuration["open_threshold"]
    )

    print(
        "Closed threshold:",
        configuration["closed_threshold"]
    )

    print(
        "Transition timeout:",
        configuration["max_transition_seconds"]
    )

    print(
        "Maximum frame gap:",
        configuration["max_frame_gap_seconds"]
    )

    print(
        "Camera backend:",
        configuration["camera_backend"]
    )

    print(
        "Measurement method:",
        configuration["measurement_method"]
    )


# ==========================================================
# 6. MAIN PROGRAM
# ==========================================================

def main():

    print("=" * 65)
    print("PERSONALIZED BASELINE LOADING AND VERIFICATION")
    print("=" * 65)

    print(f"Participant: {PARTICIPANT_ID}")
    print("Webcam required: No\n")

    data = load_personalized_baseline(
        PARTICIPANT_ID,
        verbose=True
    )

    display_baseline(data)

    # ------------------------------------------------------
    # Create verification report
    # ------------------------------------------------------

    RESULTS.mkdir(parents=True, exist_ok=True)

    report_path = (
        RESULTS
        / f"baseline_loading_verification_{PARTICIPANT_ID}.json"
    )

    report = {
        "participant_id": PARTICIPANT_ID,
        "verified_at": datetime.now().isoformat(),
        "baseline_loading_successful": True,
        "baseline_file": data["baseline_path"],
        "baseline_sha256": data["baseline_sha256"],
        "feature_count": len(data["statistics"]),
        "session_count": data["baseline"]["session_count"],
        "reference_duration_seconds": (
            data["reference_duration_seconds"]
        ),
        "zero_variance_features": (
            data["zero_variance_features"]
        ),
        "configuration": data["configuration"],
        "statistics": data["statistics"],
        "ready_for_deviation_engine_implementation": True,
        "deviation_engine_validated": False,
        "clinical_validation": False,
        "driving_validation": False
    }

    save_json(report_path, report)

    print("\n" + "=" * 65)
    print("BASELINE LOADING COMPLETED SUCCESSFULLY")
    print("=" * 65)

    print("Participant:", PARTICIPANT_ID)
    print("Accepted sessions:", data["baseline"]["session_count"])
    print("Parameters loaded:", len(data["statistics"]))
    print("Reference duration: 300 seconds")
    print("Baseline verification: PASSED")
    print("Original baseline modified: No")
    print("Participant profile modified: No")
    print("Ready for deviation engine implementation: Yes")

    print(f"\nVerification report: {report_path}")

    print("\nNEXT STEP: Stage 17.2 - Deviation Calculation Engine")


if __name__ == "__main__":

    main()
#python -m py_compile src/38_baseline_loading.py
#python src/38_baseline_loading.py