import json
import math
import hashlib
import os
import tempfile
import importlib

from pathlib import Path
from datetime import datetime

from participant_manager import (
    select_participant,
    get_participant_paths
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent

APPROVAL_STATUS = "EXPERIMENTAL_BASELINE_APPROVED"

readiness_module = importlib.import_module(
    "68_participant_calibration_readiness"
)


def read_json(path):
    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def file_hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_profile(profile):

    if profile["consent_confirmed"] is not True:
        raise ValueError("Participant consent required.")

    if profile["calibration_status"] != "PROVISIONAL":
        raise ValueError("Provisional calibration required.")

    if (
        profile["baseline_status"] != "PENDING"
        or profile["completed_sessions"] != 0
        or profile["baseline_file"] is not None
    ):
        raise ValueError("Existing baseline data detected.")


def get_readiness_report(validation_dir):

    reports = sorted(
        validation_dir.glob("calibration_readiness_*.json"),
        reverse=True
    )

    if not reports:
        raise ValueError("Run Program 68 first.")

    return reports[0]


def verify_readiness(
    report,
    participant_id,
    calibration,
    calibration_hash
):

    checks = {
        "participant_identity": (
            report["participant_id"] == participant_id
        ),

        "assessment_version": (
            report["assessment_version"] == "2.0"
        ),

        "readiness_status": (
            report["assessment_status"]
            == "EXPERIMENTAL_READINESS_CANDIDATE"
        ),

        "experimental_checks": (
            report["experimental_checks_passed"] is True
        ),

        "minimum_recordings": (
            report["recordings_assessed"] >= 2
            and len(report["recording_results"])
            == report["recordings_assessed"]
        ),

        "no_blocking_sessions": (
            not report["blocking_sessions"]
        ),

        "calibration_identity": (
            report["calibration_session_id"]
            == calibration["session_id"]
        ),

        "calibration_integrity": (
            report["calibration_sha256"]
            == calibration_hash
        ),

        "threshold_consistency": all(
            math.isclose(
                float(report[key]),
                float(calibration[key]),
                rel_tol=0,
                abs_tol=1e-8
            )
            for key in (
                "open_threshold",
                "closed_threshold"
            )
        ),

        "minimum_frame_coverage": (
            90 <= report["overall_frame_coverage"] <= 100
        ),

        "detector_configuration": (
            report["detector_version"] == "2.0"
            and report["max_frame_gap_seconds"] == 0.2
            and report["max_transition_seconds"] == 0.5
        ),

        "protected_files_preserved": (
            report["protected_files_unchanged"] is True
        ),

        "individual_recording_checks": all(
            result["experimental_checks_passed"] is True
            and len(result["checks"]) == 16
            and all(
                value is True
                for value in result["checks"].values()
            )
            for result in report["recording_results"]
        ),

        "scientific_limitations_preserved": (
            report["clinical_validation"] is False
            and report["detection_accuracy_established"] is False
            and report["event_level_ground_truth_available"]
            is False
        ),

        "approval_not_already_granted": (
            report["baseline_eligible"] is False
            and report["profile_updated"] is False
            and report["experimental_baseline_approval_required"]
            is True
        )
    }

    return checks


def atomic_update_profile(
    profile_path,
    original_bytes,
    updated_profile
):

    if profile_path.read_bytes() != original_bytes:
        raise RuntimeError(
            "Profile changed during approval."
        )

    timestamp = datetime.now().strftime(
        "%Y%m%d_%H%M%S_%f"
    )

    backup_path = profile_path.parent / (
        f"profile_backup_{timestamp}.json"
    )

    with backup_path.open("xb") as file:

        file.write(original_bytes)
        file.flush()
        os.fsync(file.fileno())

    temporary_path = None

    try:

        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=profile_path.parent,
            suffix=".tmp",
            delete=False
        ) as file:

            temporary_path = Path(file.name)

            json.dump(
                updated_profile,
                file,
                indent=4,
                allow_nan=False
            )

            file.flush()
            os.fsync(file.fileno())

        if profile_path.read_bytes() != original_bytes:
            raise RuntimeError(
                "Profile changed before update."
            )

        os.replace(temporary_path, profile_path)

    finally:

        if (
            temporary_path is not None
            and temporary_path.exists()
        ):
            temporary_path.unlink()

    if read_json(profile_path) != updated_profile:
        raise RuntimeError(
            "Updated profile verification failed."
        )

    return backup_path


def main():

    participant_id, profile = select_participant()

    verify_profile(profile)

    paths = get_participant_paths(participant_id)

    participant_dir = Path(
        paths["participant_dir"]
    ).resolve()

    profile_path = Path(
        paths["profile_path"]
    ).resolve()

    expected_dir = (
        PROJECT_ROOT
        / "baseline"
        / "profiles"
        / participant_id
    )

    if participant_dir != expected_dir:
        raise ValueError("Participant path mismatch.")

    if profile_path != participant_dir / "profile.json":
        raise ValueError("Profile path mismatch.")

    original_bytes = profile_path.read_bytes()

    if json.loads(original_bytes) != profile:
        raise RuntimeError("Profile changed after selection.")

    calibration_reference = Path(
        profile["calibration_file"]
    )

    if calibration_reference.is_absolute():
        raise ValueError("Invalid calibration path.")

    calibration_path = (
        PROJECT_ROOT / calibration_reference
    ).resolve()

    if calibration_path.parent != (
        participant_dir / "calibration"
    ):
        raise ValueError("Calibration ownership path mismatch.")

    calibration = read_json(calibration_path)

    if calibration["participant_id"] != participant_id:
        raise ValueError("Calibration ownership mismatch.")

    if (
        calibration["session_id"]
        != profile["calibration_session_id"]
    ):
        raise ValueError("Calibration session mismatch.")

    calibration_hash = file_hash(calibration_path)

    open_threshold = float(
        calibration["open_threshold"]
    )

    closed_threshold = float(
        calibration["closed_threshold"]
    )

    if not (
        math.isfinite(open_threshold)
        and math.isfinite(closed_threshold)
        and 0 <= closed_threshold < open_threshold
    ):
        raise ValueError("Invalid calibration thresholds.")

    for key in ("open_threshold", "closed_threshold"):

        if not math.isclose(
            float(calibration[key]),
            float(profile["calibration_thresholds"][key]),
            rel_tol=0,
            abs_tol=1e-8
        ):
            raise ValueError("Linked threshold mismatch.")

    validation_dir = (
        participant_dir / "controlled_validation"
    )

    if validation_dir.resolve() != validation_dir:
        raise ValueError("Invalid validation directory.")

    report_path = get_readiness_report(validation_dir)

    report = read_json(report_path)

    checks = verify_readiness(
        report,
        participant_id,
        calibration,
        calibration_hash
    )

    protected_files = [
        calibration_path,
        report_path
    ]

    current_sessions = {
        path.name
        for path in validation_dir.iterdir()
        if path.is_dir() and not path.is_symlink()
    }

    reported_sessions = {
        result["session_id"]
        for result in report["recording_results"]
    }

    reported_sessions.update(
        result["session_id"]
        for result in report["excluded_sessions"]
    )

    checks["session_inventory_consistency"] = (
        current_sessions == reported_sessions
        and len(current_sessions)
        == report["recordings_discovered"]
    )

    fresh_results_match = True

    for result in report["recording_results"]:

        session_id = result["session_id"]

        if session_id not in current_sessions:
            raise ValueError("Unknown recording session.")

        session_dir = validation_dir / session_id

        validation_report = (
            PROJECT_ROOT / result["validation_report"]
        ).resolve()

        if validation_report.parent != session_dir:
            raise ValueError("Invalid validation report path.")

        protected_files.extend([
            session_dir / "session_metadata.json",
            session_dir / "blink_events.csv",
            session_dir / "synchronized_frames.csv",
            validation_report
        ])

        fresh_result = readiness_module.assess_recording(
            session_dir,
            participant_id,
            calibration,
            calibration_hash,
            validation_report
        )

        if fresh_result != result:
            fresh_results_match = False

    checks["fresh_recording_revalidation"] = (
        fresh_results_match
    )

    protected_hashes = {
        str(path): file_hash(path)
        for path in protected_files
    }

    print("\n" + "=" * 65)
    print("EXPERIMENTAL BASELINE APPROVAL")
    print("=" * 65)

    print("Participant:", participant_id)

    for name, passed in checks.items():

        print(
            f"{name}: "
            f"{'PASS' if passed else 'FAIL'}"
        )

    print(
        f"\nApproval checks: "
        f"{sum(checks.values())}/{len(checks)} passed"
    )

    if not all(checks.values()):

        print("Approval denied.")
        print("Profile updated: False")

        return

    print("\n--- SELECTED CONFIGURATION ---")

    print("Open threshold:", open_threshold)
    print("Closed threshold:", closed_threshold)
    print("Detector version: 2.0")
    print("Maximum transition: 0.5 seconds")
    print("Maximum frame gap: 0.2 seconds")

    print("\n--- IMPORTANT LIMITATIONS ---")

    print(
        "Original protocol passed:",
        report["original_protocol_passed"]
    )

    print("Detection accuracy established: False")
    print("Clinical validation: False")

    print(
        "Approval permits experimental "
        "baseline collection only."
    )

    print(
        "Confirm only after the project guide "
        "has approved the revised criteria."
    )

    confirmation = input(
        "\nType APPROVE to authorize collection: "
    ).strip()

    if confirmation != "APPROVE":

        print("Approval cancelled.")
        print("Profile updated: False")

        return

    if not all(
        file_hash(Path(path)) == original_hash
        for path, original_hash in protected_hashes.items()
    ):
        raise RuntimeError(
            "Protected evidence changed during approval."
        )

    updated_profile = dict(profile)

    updated_profile["calibration_status"] = (
        APPROVAL_STATUS
    )

    updated_profile["experimental_baseline_approved"] = True

    updated_profile["experimental_baseline_approved_at"] = (
        datetime.now().isoformat()
    )

    updated_profile["calibration_readiness_report"] = str(
        report_path.relative_to(PROJECT_ROOT)
    )

    updated_profile["calibration_readiness_sha256"] = (
        file_hash(report_path)
    )

    updated_profile["original_controlled_protocol_passed"] = (
        report["original_protocol_passed"]
    )

    updated_profile["baseline_configuration"] = {
        "configuration": "ORIGINAL_PERSONALIZED",
        "open_threshold": open_threshold,
        "closed_threshold": closed_threshold,
        "max_transition_seconds": 0.5,
        "max_frame_gap_seconds": 0.2,
        "detector_version": "2.0",
        "detector_source": "50_refined_blink_detector",
        "measurement_method": "MediaPipe EAR",
        "validation_status": APPROVAL_STATUS
    }

    updated_profile["clinical_validation"] = False

    updated_profile["detection_accuracy_established"] = False

    updated_profile["event_level_ground_truth_available"] = False

    backup_path = atomic_update_profile(
        profile_path,
        original_bytes,
        updated_profile
    )

    protected_files_unchanged = all(
        file_hash(Path(path)) == original_hash
        for path, original_hash in protected_hashes.items()
    )

    backup_verified = (
        backup_path.read_bytes() == original_bytes
    )

    print("\n--- FINAL APPROVAL SUMMARY ---")

    print("Participant:", participant_id)

    print(
        "Calibration status:",
        updated_profile["calibration_status"]
    )

    print("Experimental baseline approved: True")

    print(
        "Original protocol passed:",
        updated_profile["original_controlled_protocol_passed"]
    )

    print("Profile updated: True")
    print("Profile backup verified:", backup_verified)

    print(
        "Protected evidence unchanged:",
        protected_files_unchanged
    )

    print(
        "Baseline status:",
        updated_profile["baseline_status"]
    )

    print(
        "Completed baseline sessions:",
        updated_profile["completed_sessions"]
    )

    print("Detection accuracy established: False")
    print("Clinical validation: False")
    print("Backup:", backup_path)

    print("=" * 65)

    if not (
        protected_files_unchanged
        and backup_verified
    ):
        raise RuntimeError(
            "Post-approval integrity review required."
        )


if __name__ == "__main__":

    try:
        main()

    except (
        ValueError,
        OSError,
        KeyError,
        TypeError,
        RuntimeError
    ) as error:

        print("\nERROR:", error)
        raise SystemExit(1)

    except KeyboardInterrupt:

        print("\nApproval cancelled.")
        raise SystemExit(1)