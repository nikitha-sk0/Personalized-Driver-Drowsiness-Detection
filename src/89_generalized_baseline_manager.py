import argparse
import importlib
import hashlib
import json
import math

from pathlib import Path
from datetime import datetime


# ==========================================================
# 1. PROJECT CONFIGURATION
# ==========================================================

ROOT = Path(__file__).resolve().parent.parent

manager = importlib.import_module(
    "participant_manager"
)

runtime = importlib.import_module(
    "74_participant_v3_runtime"
)

RESULTS = (
    ROOT / "results"
    / "Generalized_Baseline_Manager"
)

MANAGER_VERSION = "1.0"

EXPECTED_FEATURES = {
    "blink_duration",
    "eye_closing_time",
    "eye_reopening_time",
    "closed_eye_time",
    "long_closure_count",
    "blink_rate",
    "blink_variability",
    "perclos"
}


# ==========================================================
# 2. COMMON UTILITIES
# ==========================================================

def require(condition, message):

    if not condition:

        raise RuntimeError(message)


def file_hash(path):

    return hashlib.sha256(
        Path(path).read_bytes()
    ).hexdigest()


def timestamp_now():

    return datetime.now().strftime(
        "%Y%m%d_%H%M%S_%f"
    )


def protected_snapshot():

    files = {}

    for path in (ROOT / "src").glob("*.py"):

        if path.is_file():

            files[path] = file_hash(path)

    for path in (ROOT / "baseline").rglob("*"):

        if path.is_file():

            files[path] = file_hash(path)

    return files


def verify_protected(protected):

    for path, digest in protected.items():

        require(
            path.is_file(),
            f"Protected file missing: {path}"
        )

        require(
            file_hash(path) == digest,
            f"Protected file changed: {path}"
        )

    return True


# ==========================================================
# 3. PARTICIPANT BASELINE STATUS
# ==========================================================

def inspect_participant(participant_id):

    participant_id = (
        manager.validate_participant_id(
            participant_id
        )
    )

    paths = manager.get_participant_paths(
        participant_id
    )

    profile_path = paths["profile_path"]

    if not profile_path.is_file():

        return {
            "participant_id": participant_id,
            "registered": False,
            "status": "REGISTRATION_REQUIRED",
            "monitoring_available": False
        }

    profile = manager.load_participant(
        participant_id
    )

    baseline_status = profile.get(
        "baseline_status",
        "PENDING"
    )

    calibration_status = profile.get(
        "calibration_status",
        "PENDING"
    )

    baseline_reference = profile.get(
        "baseline_file"
    )

    active = profile.get(
        "baseline_activated"
    ) is True

    legacy_v2 = (
        paths["participant_dir"]
        / "personalized_baseline_v2.json"
    )

    if active:

        status = "ACTIVE_BASELINE_AVAILABLE"

    elif (
        participant_id == "P001"
        and legacy_v2.is_file()
    ):

        status = "LEGACY_BASELINE_AVAILABLE"

    elif baseline_status == "SESSIONS_VERIFIED":

        status = "GENERATION_OR_ACTIVATION_REQUIRED"

    elif baseline_status == "GENERATED_PROVISIONAL":

        status = "BASELINE_VERIFICATION_REQUIRED"

    else:

        status = "ONBOARDING_REQUIRED"

    return {
        "participant_id": participant_id,
        "registered": True,
        "status": status,
        "calibration_status": calibration_status,
        "baseline_status": baseline_status,
        "baseline_reference": baseline_reference,
        "baseline_activated": active,
        "completed_sessions": profile.get(
            "completed_sessions", 0
        ),
        "required_sessions": profile.get(
            "required_sessions", 3
        ),
        "monitoring_available": status in {
            "ACTIVE_BASELINE_AVAILABLE",
            "LEGACY_BASELINE_AVAILABLE"
        }
    }


# ==========================================================
# 4. COMMON BASELINE VALIDATION
# ==========================================================

def validate_runtime_data(data, participant_id):

    checks = {}

    def check(name, condition):

        require(condition, name)

        checks[name] = True

        print(f"[PASS] {name}")

    baseline = data["baseline"]

    config = data["configuration"]

    statistics = data["statistics"]

    baseline_path = Path(
        data["baseline_path"]
    ).resolve()

    participant_dir = (
        manager.get_participant_paths(
            participant_id
        )["participant_dir"].resolve()
    )

    check(
        "Participant identity verified",
        data["participant_id"] == participant_id
        and baseline["participant_id"]
        == participant_id
    )

    check(
        "Participant consent verified",
        data["profile"]["consent_confirmed"]
        is True
    )

    check(
        "Baseline version supported",
        str(baseline["baseline_version"])
        in {"2.0", "3.0"}
    )

    check(
        "Baseline version consistent",
        str(data["baseline_version"])
        == str(baseline["baseline_version"])
    )

    check(
        "Eight personalized parameters verified",
        set(statistics) == EXPECTED_FEATURES
    )

    check(
        "Baseline belongs to selected participant",
        baseline_path.is_relative_to(
            participant_dir
        )
    )

    check(
        "Baseline file exists",
        baseline_path.is_file()
    )

    check(
        "Baseline SHA-256 verified",
        file_hash(baseline_path)
        == data["baseline_sha256"]
    )

    open_threshold = float(
        config["open_threshold"]
    )

    closed_threshold = float(
        config["closed_threshold"]
    )

    check(
        "Personalized threshold order verified",
        math.isfinite(open_threshold)
        and math.isfinite(closed_threshold)
        and 0 <= closed_threshold < open_threshold
    )

    check(
        "Maximum frame gap verified",
        math.isclose(
            float(config["max_frame_gap_seconds"]),
            0.2,
            abs_tol=1e-9
        )
    )

    check(
        "Reference observation duration verified",
        math.isclose(
            float(data["reference_duration_seconds"]),
            300.0,
            abs_tol=1e-9
        )
    )

    for name in sorted(EXPECTED_FEATURES):

        feature = statistics[name]

        mean = float(feature["mean"])

        deviation = float(
            feature["standard_deviation"]
        )

        check(
            f"{name}: statistics verified",
            math.isfinite(mean)
            and math.isfinite(deviation)
            and mean >= 0
            and deviation >= 0
        )

    check(
        "Zero variance features verified",
        set(data["zero_variance_features"])
        == {
            name
            for name, values in statistics.items()
            if float(
                values["standard_deviation"]
            ) == 0.0
        }
    )

    return checks


# ==========================================================
# 5. GENERALIZED BASELINE SELECTION
# ==========================================================

def load_baseline(
    participant_id,
    selection="active"
):

    participant_id = (
        manager.validate_participant_id(
            participant_id
        )
    )

    status = inspect_participant(
        participant_id
    )

    require(
        status["registered"],
        "Participant registration required."
    )

    require(
        selection in {"active", "experimental"},
        "Invalid baseline selection."
    )

    if selection == "experimental":

        # Compatibility bridge for the existing
        # independently verified P002 candidate.

        require(
            participant_id == "P002",
            "No supported experimental candidate "
            "for this participant."
        )

        experimental = importlib.import_module(
            "84_experimental_runtime_integration"
        )

        data = experimental.load_candidate()

        route = "EXPERIMENTAL_V3"

        require(
            data["baseline_activated"] is False,
            "Experimental candidate must remain inactive."
        )

    else:

        require(
            status["monitoring_available"],
            f"Participant is not ready: "
            f"{status['status']}"
        )

        # Program 74 already handles the legacy
        # P001 and dynamic V2 loading routes.

        loaded = runtime.load_baseline(
            participant_id
        )

        if isinstance(loaded, tuple):

            candidates = [
                item for item in loaded
                if isinstance(item, dict)
                and "baseline" in item
                and "configuration" in item
                and "statistics" in item
                and item.get("participant_id")
                == participant_id
            ]

            require(
                len(candidates) == 1,
                "Unexpected Program 74 return structure."
            )

            data = candidates[0]

        else:

            require(
                isinstance(loaded, dict),
                "Unsupported baseline loader return type."
            )

            data = loaded

        route = (
            "LEGACY_V2"
            if status["status"]
            == "LEGACY_BASELINE_AVAILABLE"
            else "DYNAMIC_V2"
        )

    print("\n--- COMMON BASELINE VALIDATION ---")

    checks = validate_runtime_data(
        data,
        participant_id
    )

    result = dict(data)

    result["baseline_selection_route"] = route

    result["manager_version"] = MANAGER_VERSION

    result["manager_verification_checks"] = checks

    result["experimental_selection"] = (
        selection == "experimental"
    )

    return result


# ==========================================================
# 6. DISPLAY REGISTERED PARTICIPANTS
# ==========================================================

def display_participants():

    participants = manager.list_participants()

    print("\n--- REGISTERED PARTICIPANTS ---")

    if not participants:

        print("No participants registered.")

        return

    for participant_id in participants:

        status = inspect_participant(
            participant_id
        )

        print(
            participant_id,
            "|",
            status["status"],
            "| Sessions:",
            f"{status['completed_sessions']}/"
            f"{status['required_sessions']}"
        )


# ==========================================================
# 7. BASELINE VERIFICATION REPORT
# ==========================================================

def save_verification_report(
    data,
    protected_count
):

    participant_id = data["participant_id"]

    output_dir = RESULTS / participant_id

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    checks = data[
        "manager_verification_checks"
    ]

    report = {
        "manager_version": MANAGER_VERSION,
        "participant_id": participant_id,
        "verified_at": datetime.now().isoformat(),
        "baseline_version":
            data["baseline_version"],
        "selection_route":
            data["baseline_selection_route"],
        "experimental_selection":
            data["experimental_selection"],
        "baseline_file":
            str(data["baseline_path"]),
        "baseline_sha256":
            data["baseline_sha256"],
        "baseline_activated":
            data["baseline_activated"],
        "configuration":
            data["configuration"],
        "feature_count":
            len(data["statistics"]),
        "verification_checks": checks,
        "verification_passed":
            all(checks.values()),
        "protected_files_verified":
            protected_count,
        "protected_files_unchanged": True,
        "participant_profile_modified": False,
        "baseline_modified": False,
        "webcam_opened": False,
        "clinical_validation": False,
        "driving_validation": False
    }

    path = output_dir / (
        f"baseline_manager_verification_"
        f"{timestamp_now()}.json"
    )

    with path.open(
        "x",
        encoding="utf-8"
    ) as file:

        json.dump(
            report,
            file,
            indent=2,
            allow_nan=False
        )

    return path


# ==========================================================
# 8. MAIN PROGRAM
# ==========================================================

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--mode",
        choices=[
            "list",
            "status",
            "check"
        ],
        default="list"
    )

    parser.add_argument(
        "--participant",
        type=str
    )

    parser.add_argument(
        "--selection",
        choices=[
            "active",
            "experimental"
        ],
        default="active"
    )

    args = parser.parse_args()

    if args.mode == "list":

        display_participants()

        return

    require(
        args.participant is not None,
        "Provide --participant P001."
    )

    participant_id = (
        manager.validate_participant_id(
            args.participant
        )
    )

    if args.mode == "status":

        status = inspect_participant(
            participant_id
        )

        print(
            json.dumps(
                status,
                indent=2
            )
        )

        return

    protected = protected_snapshot()

    try:

        data = load_baseline(
            participant_id,
            args.selection
        )

    finally:

        verify_protected(protected)

    checks = data[
        "manager_verification_checks"
    ]

    report_path = save_verification_report(
        data,
        len(protected)
    )

    print("\n" + "=" * 65)

    print("GENERALIZED BASELINE MANAGER SUMMARY")

    print("=" * 65)

    print("Participant:", participant_id)

    print(
        "Baseline version:",
        data["baseline_version"]
    )

    print(
        "Selection route:",
        data["baseline_selection_route"]
    )

    print(
        "Baseline activated:",
        data["baseline_activated"]
    )

    print(
        "Experimental selection:",
        data["experimental_selection"]
    )

    print(
        "Open threshold:",
        data["configuration"]["open_threshold"]
    )

    print(
        "Closed threshold:",
        data["configuration"]["closed_threshold"]
    )

    print("Personalized parameters: 8/8")

    print(
        "Manager verification checks:",
        f"{sum(checks.values())}/{len(checks)}"
    )

    print(
        "Protected files verified:",
        len(protected)
    )

    print("Protected files unchanged: True")

    print("Participant profile modified: False")

    print("Baseline modified: False")

    print("Webcam opened: False")

    print("\nReport:", report_path)

    print("\nGENERALIZED BASELINE VERIFICATION PASSED")


if __name__ == "__main__":

    main()