
import json
import math
import re
import statistics
import os
import tempfile

from pathlib import Path
from datetime import datetime

from participant_manager import (
    select_participant,
    get_participant_paths,
    load_participant
)


# ==========================================
# 1. CONFIGURATION
# ==========================================

ROOT = Path(__file__).resolve().parent.parent

MINIMUM_COVERAGE = 0.90
MINIMUM_SAMPLES = 30
MINIMUM_EAR_RANGE = 0.05


# ==========================================
# 2. VERIFY PARTICIPANT ELIGIBILITY
# ==========================================

def verify_participant(profile):

    if profile.get("consent_confirmed") is not True:
        raise ValueError(
            "Participant consent is required."
        )

    if profile.get("completed_sessions") != 0:
        raise ValueError(
            "Baseline sessions already exist."
        )

    if profile.get("calibration_file") is not None:
        raise ValueError(
            "A calibration is already linked."
        )

    if profile.get("calibration_status") != "PENDING":
        raise ValueError(
            "Participant calibration status is not PENDING."
        )

    if profile.get("baseline_status") != "PENDING":
        raise ValueError(
            "Participant already has baseline information."
        )

    if profile.get("baseline_file") is not None:
        raise ValueError(
            "A baseline file is already linked."
        )


# ==========================================
# 3. VERIFY PARTICIPANT PATHS
# ==========================================

def verify_paths(participant_id):

    paths = get_participant_paths(participant_id)

    profiles_dir = ROOT / "baseline" / "profiles"

    participant_dir = (
        profiles_dir / participant_id
    )

    profile_path = (
        participant_dir / "profile.json"
    )

    calibration_dir = (
        participant_dir / "calibration"
    )

    expected_paths = [
        profiles_dir,
        participant_dir,
        profile_path,
        calibration_dir
    ]

    for path in expected_paths:

        if path.resolve() != path:
            raise ValueError(
                f"Unsafe participant path: {path}"
            )

    if paths["profile_path"] != profile_path:
        raise ValueError(
            "Participant profile path mismatch."
        )

    if paths["calibration_dir"] != calibration_dir:
        raise ValueError(
            "Calibration directory mismatch."
        )

    if not profile_path.is_file():
        raise FileNotFoundError(
            "Participant profile not found."
        )

    if not calibration_dir.is_dir():
        raise FileNotFoundError(
            "Participant calibration directory not found."
        )

    return profile_path, calibration_dir


# ==========================================
# 4. DISCOVER CALIBRATION FILES
# ==========================================

def select_calibration_file(
    participant_id,
    calibration_dir
):

    pattern = (
        f"ear_calibration_{participant_id}_*.json"
    )

    calibration_files = sorted(
        calibration_dir.glob(pattern),
        key=lambda path: path.name,
        reverse=True
    )

    calibration_files = [
        path for path in calibration_files
        if path.is_file()
        and path.resolve() == path
    ]

    if not calibration_files:
        raise FileNotFoundError(
            f"No calibration files found "
            f"for {participant_id}."
        )

    print("\n--- Available Calibration Files ---")

    for index, path in enumerate(
        calibration_files,
        start=1
    ):

        print(f"{index}. {path.name}")

    choice = input(
        "\nSelect calibration file number: "
    ).strip()

    if not choice.isdigit():
        raise ValueError(
            "Invalid calibration file selection."
        )

    index = int(choice) - 1

    if not 0 <= index < len(calibration_files):
        raise ValueError(
            "Calibration file selection out of range."
        )

    selected_path = calibration_files[index]

    if (
        selected_path.resolve() != selected_path
        or selected_path.parent != calibration_dir
    ):

        raise ValueError(
            "Unsafe calibration file location."
        )

    return selected_path


# ==========================================
# 5. LOAD CALIBRATION JSON
# ==========================================

def load_calibration(calibration_path):

    with open(
        calibration_path,
        "r",
        encoding="utf-8"
    ) as file:

        calibration = json.load(file)

    if not isinstance(calibration, dict):
        raise ValueError(
            "Invalid calibration JSON structure."
        )

    return calibration


# ==========================================
# 6. VERIFY CALIBRATION OWNERSHIP
# ==========================================

def verify_ownership(
    participant_id,
    calibration,
    calibration_path
):

    if calibration.get("participant_id") != participant_id:

        raise ValueError(
            "Calibration participant ID mismatch."
        )

    session_id = calibration.get("session_id")

    if not isinstance(session_id, str):
        raise ValueError(
            "Invalid calibration session ID."
        )

    if not re.fullmatch(
        r"[0-9]{8}_[0-9]{6}_[0-9]{6}",
        session_id
    ):

        raise ValueError(
            "Invalid calibration session ID format."
        )

    expected_filename = (
        f"ear_calibration_{participant_id}_"
        f"{session_id}.json"
    )

    if calibration_path.name != expected_filename:

        raise ValueError(
            "Calibration filename and session ID mismatch."
        )

    if calibration.get("calibration_version") != "3.0":

        raise ValueError(
            "Unsupported calibration version."
        )

    if calibration.get("measurement_method") != "MediaPipe EAR":

        raise ValueError(
            "Unexpected calibration measurement method."
        )

    if calibration.get("validation_status") != "Provisional":

        raise ValueError(
            "Unexpected calibration validation status."
        )

    if calibration.get("clinical_validation") is not False:

        raise ValueError(
            "Unexpected clinical validation status."
        )

    print("Calibration ownership verification passed.")


# ==========================================
# 7. VERIFY NUMERIC VALUES
# ==========================================

def get_numeric_value(data, key):

    value = data[key]

    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
    ):

        raise ValueError(
            f"Invalid numeric field: {key}"
        )

    value = float(value)

    if not math.isfinite(value):

        raise ValueError(
            f"Non-finite numeric field: {key}"
        )

    return value


# ==========================================
# 8. VERIFY SAMPLE ARRAYS
# ==========================================

def verify_samples(
    calibration,
    sample_key,
    count_key
):

    samples = calibration.get(sample_key)

    reported_count = calibration.get(count_key)

    if not isinstance(samples, list):

        raise ValueError(
            f"Invalid sample array: {sample_key}"
        )

    if type(reported_count) is not int:

        raise ValueError(
            f"Invalid sample count: {count_key}"
        )

    if len(samples) != reported_count:

        raise ValueError(
            f"Sample count mismatch: {sample_key}"
        )

    if len(samples) < MINIMUM_SAMPLES:

        raise ValueError(
            f"Insufficient samples: {sample_key}"
        )

    for value in samples:

        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
            or value < 0
        ):

            raise ValueError(
                f"Invalid EAR sample: {sample_key}"
            )

    return samples


# ==========================================
# 9. VERIFY CALIBRATION QUALITY
# ==========================================

def verify_calibration(calibration):

    open_median = get_numeric_value(
        calibration,
        "open_ear_median"
    )

    closed_median = get_numeric_value(
        calibration,
        "closed_ear_median"
    )

    open_threshold = get_numeric_value(
        calibration,
        "open_threshold"
    )

    closed_threshold = get_numeric_value(
        calibration,
        "closed_threshold"
    )

    ear_range = get_numeric_value(
        calibration,
        "ear_range"
    )

    open_coverage = get_numeric_value(
        calibration,
        "open_measurement_coverage"
    )

    closed_coverage = get_numeric_value(
        calibration,
        "closed_measurement_coverage"
    )

    # Verify threshold ordering

    if not (
        0 <= closed_median
        < closed_threshold
        < open_threshold
        < open_median
    ):

        raise ValueError(
            "Invalid EAR threshold ordering."
        )

    # Verify measurement coverage

    if not (
        MINIMUM_COVERAGE <= open_coverage <= 1.0
        and MINIMUM_COVERAGE <= closed_coverage <= 1.0
    ):

        raise ValueError(
            "Insufficient calibration coverage."
        )

    # Verify sample arrays

    open_samples = verify_samples(
        calibration,
        "open_samples",
        "open_sample_count"
    )

    closed_samples = verify_samples(
        calibration,
        "closed_samples",
        "closed_sample_count"
    )

    # Independently verify median values

    if not math.isclose(
        statistics.median(open_samples),
        open_median,
        rel_tol=1e-9,
        abs_tol=1e-9
    ):

        raise ValueError(
            "Open-eye median mismatch."
        )

    if not math.isclose(
        statistics.median(closed_samples),
        closed_median,
        rel_tol=1e-9,
        abs_tol=1e-9
    ):

        raise ValueError(
            "Closed-eye median mismatch."
        )

    # Verify EAR range

    expected_range = (
        open_median - closed_median
    )

    if expected_range < MINIMUM_EAR_RANGE:

        raise ValueError(
            "Insufficient EAR separation."
        )

    if not math.isclose(
        ear_range,
        expected_range,
        rel_tol=1e-9,
        abs_tol=1e-9
    ):

        raise ValueError(
            "EAR range calculation mismatch."
        )

    # Independently verify threshold formulas

    expected_closed_threshold = (
        closed_median + 0.20 * expected_range
    )

    expected_open_threshold = (
        closed_median + 0.80 * expected_range
    )

    if not math.isclose(
        closed_threshold,
        expected_closed_threshold,
        rel_tol=1e-9,
        abs_tol=1e-9
    ):

        raise ValueError(
            "Closed threshold calculation mismatch."
        )

    if not math.isclose(
        open_threshold,
        expected_open_threshold,
        rel_tol=1e-9,
        abs_tol=1e-9
    ):

        raise ValueError(
            "Open threshold calculation mismatch."
        )

    print("Calibration quality verification passed.")

    return {

        "open_ear_median": open_median,

        "closed_ear_median": closed_median,

        "open_threshold": open_threshold,

        "closed_threshold": closed_threshold
    }


# ==========================================
# 10. DISPLAY LINKING PREVIEW
# ==========================================

def display_preview(
    participant_id,
    calibration_path,
    calibration,
    thresholds
):

    print("\n--- Calibration Linking Preview ---")

    print("Participant:", participant_id)

    print(
        "Calibration session:",
        calibration["session_id"]
    )

    print(
        "Calibration file:",
        calibration_path.name
    )

    print(
        "Open-eye median:",
        round(thresholds["open_ear_median"], 4)
    )

    print(
        "Closed-eye median:",
        round(thresholds["closed_ear_median"], 4)
    )

    print(
        "Open threshold:",
        round(thresholds["open_threshold"], 4)
    )

    print(
        "Closed threshold:",
        round(thresholds["closed_threshold"], 4)
    )

    print(
        f"Open coverage: "
        f"{calibration['open_measurement_coverage'] * 100:.2f}%"
    )

    print(
        f"Closed coverage: "
        f"{calibration['closed_measurement_coverage'] * 100:.2f}%"
    )

    print("New calibration status: PROVISIONAL")

    print("Baseline status: PENDING")


# ==========================================
# 11. BACKUP AND UPDATE PROFILE
# ==========================================

def link_calibration(
    participant_id,
    profile_path,
    original_profile,
    calibration_path,
    calibration,
    thresholds
):

    # Recheck the participant profile before writing

    current_profile = load_participant(
        participant_id
    )

    if current_profile != original_profile:

        raise ValueError(
            "Participant profile changed during linking."
        )

    verify_participant(current_profile)

    verify_paths(participant_id)

    if load_calibration(calibration_path) != calibration:

        raise ValueError(
            "Calibration file changed during linking."
        )

    verify_ownership(
        participant_id,
        calibration,
        calibration_path
    )

    # Preserve the existing profile contents

    original_bytes = profile_path.read_bytes()

    if json.loads(original_bytes) != current_profile:

        raise ValueError(
            "Participant profile changed before backup."
        )

    timestamp = datetime.now().strftime(
        "%Y%m%d_%H%M%S_%f"
    )

    backup_path = profile_path.with_name(
        f"profile_backup_{timestamp}.json"
    )

    # Prepare the updated profile

    updated_profile = current_profile.copy()

    updated_profile["calibration_file"] = (
        calibration_path.relative_to(ROOT).as_posix()
    )

    updated_profile["calibration_status"] = (
        "PROVISIONAL"
    )

    updated_profile["calibration_session_id"] = (
        calibration["session_id"]
    )

    updated_profile["calibration_thresholds"] = (
        thresholds
    )

    updated_profile["calibration_linked_at"] = (
        datetime.now().isoformat()
    )

    # Serialize before modifying any profile files

    updated_json = json.dumps(
        updated_profile,
        indent=4,
        allow_nan=False
    )

    # Exclusive backup creation

    with open(backup_path, "xb") as file:

        file.write(original_bytes)

        file.flush()

        os.fsync(file.fileno())

    # Create a unique temporary file

    temp_path = None

    try:

        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=profile_path.parent,
            prefix="profile_update_",
            suffix=".tmp",
            delete=False
        ) as file:

            temp_path = Path(file.name)

            file.write(updated_json)

            file.flush()

            os.fsync(file.fileno())

        if profile_path.read_bytes() != original_bytes:

            raise ValueError(
                "Profile changed before final replacement."
            )

        # Atomic replacement of the profile

        os.replace(
            temp_path,
            profile_path
        )

    finally:

        if (
            temp_path is not None
            and temp_path.exists()
        ):

            temp_path.unlink()

    return backup_path, updated_profile


# ==========================================
# 12. VERIFY UPDATED PROFILE
# ==========================================

def verify_updated_profile(
    participant_id,
    updated_profile
):

    saved_profile = load_participant(
        participant_id
    )

    if saved_profile != updated_profile:

        raise RuntimeError(
            "Saved profile verification failed."
        )

    if saved_profile["calibration_status"] != "PROVISIONAL":

        raise RuntimeError(
            "Unexpected saved calibration status."
        )

    if saved_profile["baseline_status"] != "PENDING":

        raise RuntimeError(
            "Unexpected saved baseline status."
        )

    if saved_profile["completed_sessions"] != 0:

        raise RuntimeError(
            "Unexpected baseline session count."
        )

    print("Updated profile verification passed.")


# ==========================================
# 13. MAIN PROGRAM
# ==========================================

def main():

    try:

        participant_id, profile = (
            select_participant()
        )

        verify_participant(profile)

        profile_path, calibration_dir = (
            verify_paths(participant_id)
        )

        calibration_path = (
            select_calibration_file(
                participant_id,
                calibration_dir
            )
        )

        calibration = load_calibration(
            calibration_path
        )

        verify_ownership(
            participant_id,
            calibration,
            calibration_path
        )

        thresholds = verify_calibration(
            calibration
        )

        display_preview(
            participant_id,
            calibration_path,
            calibration,
            thresholds
        )

        confirmation = input(
            f"\nLink this calibration to "
            f"{participant_id}? (y/n): "
        ).strip().lower()

        if confirmation != "y":

            print("\nCalibration linking cancelled.")

            print("Participant profile was not updated.")

            return

        backup_path, updated_profile = (
            link_calibration(
                participant_id,
                profile_path,
                profile,
                calibration_path,
                calibration,
                thresholds
            )
        )

        verify_updated_profile(
            participant_id,
            updated_profile
        )

        print("\n" + "=" * 55)

        print("PARTICIPANT CALIBRATION LINKING")

        print("=" * 55)

        print("Participant:", participant_id)

        print(
            "Calibration status:",
            updated_profile["calibration_status"]
        )

        print(
            "Baseline status:",
            updated_profile["baseline_status"]
        )

        print(
            "Linked calibration:",
            updated_profile["calibration_file"]
        )

        print("\nBackup saved to:")

        print(backup_path)

        print("\nUpdated profile saved to:")

        print(profile_path)

        print("\nCalibration linked successfully!")

        print(
            "Independent threshold validation "
            "is still required."
        )

        print("=" * 55)

    except (
        ValueError,
        OSError,
        RuntimeError,
        KeyError,
        TypeError,
        OverflowError
    ) as error:

        print("\nCalibration linking failed.")

        print("Reason:", error)

        raise SystemExit(1)

    except KeyboardInterrupt:

        print("\nCalibration linking interrupted.")

        raise SystemExit(1)


if __name__ == "__main__":

    main()


# Execution command:
# python src/64_participant_calibration_linking.py
