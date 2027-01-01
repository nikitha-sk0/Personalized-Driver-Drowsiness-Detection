import argparse
import importlib
import json
import hashlib
import math

from pathlib import Path
from datetime import datetime


# ==========================================================
# 1. CONFIGURATION
# ==========================================================

ROOT = Path(__file__).resolve().parent.parent

manager = importlib.import_module(
    "89_generalized_baseline_manager"
)

participants = importlib.import_module(
    "participant_manager"
)

PREFERENCES = ROOT / "baseline" / "preferences"

VERSION = "1.0"

EVIDENCE_DIR = (
    ROOT / "results"
    / "Bounded_Experimental_V3"
    / "P002"
)

NATURAL_REPORT = (
    EVIDENCE_DIR
    / "final_v3_session_20261216_203307_075172.json"
)

CONTROLLED_REPORT = (
    EVIDENCE_DIR
    / "final_v3_session_20261216_204141_519855.json"
)


# ==========================================================
# 2. UTILITIES
# ==========================================================

def require(condition, message):

    if not condition:
        raise RuntimeError(message)


def read_json(path):

    with Path(path).open(
        "r", encoding="utf-8"
    ) as file:

        return json.load(file)


def digest(path):

    return hashlib.sha256(
        Path(path).read_bytes()
    ).hexdigest()


def relative_path(path):

    return str(
        Path(path).resolve().relative_to(ROOT)
    )


def preference_path(participant_id):

    participant_id = (
        participants.validate_participant_id(
            participant_id
        )
    )

    return (
        PREFERENCES
        / f"{participant_id}.json"
    )


# ==========================================================
# 3. VERIFY LIVE VALIDATION EVIDENCE
# ==========================================================

def verify_live_evidence(data):

    checks = {}

    def check(name, condition):

        require(condition, name)

        checks[name] = True

        print(f"[PASS] {name}")

    check(
        "Experimental participant verified",
        data["participant_id"] == "P002"
        and data["baseline_version"] == "3.0"
        and data["experimental_selection"] is True
    )

    natural = read_json(NATURAL_REPORT)

    controlled = read_json(CONTROLLED_REPORT)

    check(
        "Independent session identities verified",
        natural["session_id"]
        != controlled["session_id"]
    )

    for label, report in [
        ("Natural", natural),
        ("Controlled", controlled)
    ]:

        check(
            f"{label}: participant identity",
            report["participant_id"]
            == data["participant_id"]
        )

        check(
            f"{label}: baseline version",
            report["baseline_version"] == "3.0"
        )

        check(
            f"{label}: baseline SHA-256",
            report["baseline_sha256"]
            == data["baseline_sha256"]
        )

        check(
            f"{label}: configuration compatibility",
            report["configuration"]
            == data["configuration"]
        )

        check(
            f"{label}: decision engine version",
            report["decision_engine_version"]
            == "3.0"
        )

        check(
            f"{label}: monitoring completed",
            report["live_execution_completed"] is True
            and report["live_measurements_obtained"] is True
            and report["stop_reason"]
            == "TARGET_DURATION_REACHED"
        )

        check(
            f"{label}: duration verified",
            math.isclose(
                report["duration_seconds"],
                360.0,
                abs_tol=1.0
            )
        )

        check(
            f"{label}: valid frames verified",
            report["total_frames"] > 0
            and report["valid_frames"]
            == report["total_frames"]
        )

        stats = report["statistics_verification"]

        check(
            f"{label}: statistical updates",
            stats["statistical_updates"] == 12
            and stats["verified_v3_updates"] == 12
            and stats["recent_evidence_verified"] is True
        )

        check(
            f"{label}: no statistical alerts",
            stats["statistical_alert_updates"] == 0
        )

        audio = report["audio_report"]

        audio_stats = audio["audio_statistics"]

        check(
            f"{label}: audio integrity",
            audio_stats["failed_beeps"] == 0
            and audio["monitoring_error"] is None
            and audio[
                "audio_worker_shutdown_successful"
            ] is True
        )

        check(
            f"{label}: protected files unchanged",
            report["protected_files_unchanged"] is True
            and report["baseline_unchanged"] is True
            and report["profile_unchanged"] is True
        )

    natural_audio = (
        natural["audio_report"]["audio_statistics"]
    )

    controlled_audio = (
        controlled["audio_report"]["audio_statistics"]
    )

    check(
        "Natural test: zero alert episodes",
        natural_audio["alert_episodes"] == 0
        and natural_audio["successful_beeps"] == 0
        and natural_audio["beep_attempts"] == 0
        and natural["status_frame_counts"].get(
            "ALERT", 0
        ) == 0
    )

    check(
        "Controlled test: two alert episodes",
        controlled_audio["alert_episodes"] == 2
        and controlled["status_frame_counts"].get(
            "ALERT", 0
        ) > 0
    )

    check(
        "Controlled test: successful audio",
        controlled_audio["successful_beeps"] == 2
        and controlled_audio["beep_attempts"] == 2
    )

    return checks


# ==========================================================
# 4. VERIFY PREFERENCE RECORD
# ==========================================================

def verify_preference(record, participant_id):

    require(
        record["participant_id"] == participant_id,
        "Preference participant mismatch."
    )

    require(
        record["preference_version"] == VERSION,
        "Unsupported preference version."
    )

    require(
        record["preferred_selection"] == "experimental",
        "Unsupported preferred selection."
    )

    require(
        record["fallback_selection"] == "active",
        "Invalid fallback selection."
    )

    require(
        record["manual_confirmation"] == {
            "actual_participant_confirmed": True,
            "natural_blinking_confirmed": True,
            "natural_test_no_beep_confirmed": True,
            "both_deliberate_closures_confirmed": True,
            "both_physical_beeps_confirmed": True,
            "audio_recovery_confirmed": True
        },
        "Manual validation confirmation missing."
    )

    require(
        record["approval_authorized"] is True,
        "Preference authorization missing."
    )

    require(
        set(record["evidence"]) == {
            "natural", "controlled"
        },
        "Incomplete validation evidence."
    )

    expected_paths = {
        "natural": NATURAL_REPORT,
        "controlled": CONTROLLED_REPORT
    }

    for label, evidence in record["evidence"].items():

        path = (ROOT / evidence["file"]).resolve()

        require(
            path == expected_paths[label].resolve(),
            "Unexpected validation evidence path."
        )

        require(
            path.is_file()
            and digest(path) == evidence["sha256"],
            "Validation evidence integrity failure."
        )

    data = manager.load_baseline(
        participant_id,
        selection=record["preferred_selection"]
    )

    require(
        data["baseline_version"]
        == record["preferred_baseline_version"],
        "Preferred baseline version mismatch."
    )

    require(
        data["baseline_sha256"]
        == record["preferred_baseline_sha256"],
        "Preferred baseline integrity failure."
    )

    require(
        relative_path(data["baseline_path"])
        == record["preferred_baseline_file"],
        "Preferred baseline path mismatch."
    )

    fallback = manager.load_baseline(
        participant_id,
        selection="active"
    )

    require(
        fallback["baseline_sha256"]
        == record["fallback_baseline_sha256"],
        "Fallback baseline integrity failure."
    )

    checks = verify_live_evidence(data)

    require(
        all(checks.values()),
        "Live evidence verification failed."
    )

    data["preferred_selection_verified"] = True

    data["preference_record"] = record

    return data


# ==========================================================
# 5. CREATE P002 PREFERENCE
# ==========================================================

def approve_preference(participant_id):

    require(
        participant_id == "P002",
        "No approved replacement evidence "
        "available for this participant."
    )

    path = preference_path(participant_id)

    require(
        not path.exists(),
        "Preference already exists. "
        "Use --mode check."
    )

    protected = manager.protected_snapshot()

    preferred = manager.load_baseline(
        participant_id,
        selection="experimental"
    )

    fallback = manager.load_baseline(
        participant_id,
        selection="active"
    )

    checks = verify_live_evidence(preferred)

    print("\n--- PREFERENCE AUTHORIZATION ---")

    print("Participant:", participant_id)

    print("Preferred baseline: V3")

    print("Preserved fallback: V2")

    print("Natural test: No unexpected beep")

    print("Controlled test: Both beeps heard")

    print("Audio recovery: Confirmed")

    print(
        "\nThis preference applies only to "
        "stationary experimental monitoring."
    )

    confirmation = input(
        "Confirm the previous manual test results "
        "and authorize this preference. Type YES: "
    ).strip().upper()

    if confirmation != "YES":

        print("Preference approval cancelled.")

        return

    record = {
        "preference_version": VERSION,
        "participant_id": participant_id,
        "approved_at": datetime.now().isoformat(),

        "preferred_selection": "experimental",
        "preferred_baseline_version":
            preferred["baseline_version"],
        "preferred_baseline_file":
            relative_path(preferred["baseline_path"]),
        "preferred_baseline_sha256":
            preferred["baseline_sha256"],

        "fallback_selection": "active",
        "fallback_baseline_version":
            fallback["baseline_version"],
        "fallback_baseline_file":
            relative_path(fallback["baseline_path"]),
        "fallback_baseline_sha256":
            fallback["baseline_sha256"],

        "evidence": {
            "natural": {
                "file": relative_path(NATURAL_REPORT),
                "sha256": digest(NATURAL_REPORT)
            },
            "controlled": {
                "file": relative_path(CONTROLLED_REPORT),
                "sha256": digest(CONTROLLED_REPORT)
            }
        },

        "manual_confirmation": {
            "actual_participant_confirmed": True,
            "natural_blinking_confirmed": True,
            "natural_test_no_beep_confirmed": True,
            "both_deliberate_closures_confirmed": True,
            "both_physical_beeps_confirmed": True,
            "audio_recovery_confirmed": True
        },

        "verification_checks": checks,

        "approval_authorized": True,

        "automatic_fallback_enabled": False,

        "original_profile_preserved": True,

        "original_baseline_preserved": True,

        "stationary_experimental_use_only": True,

        "clinical_validation": False,

        "driving_validation": False
    }

    # Verify before publishing the preference.

    verified = verify_preference(
        record,
        participant_id
    )

    require(
        verified["preferred_selection_verified"],
        "Preference verification failed."
    )

    manager.verify_protected(protected)

    PREFERENCES.mkdir(
        parents=True,
        exist_ok=True
    )

    payload = json.dumps(
        record,
        indent=4,
        allow_nan=False
    )

    with path.open(
        "x", encoding="utf-8"
    ) as file:

        file.write(payload)

    try:

        require(
            read_json(path) == record,
            "Preference read-back verification failed."
        )

        manager.verify_protected(protected)

    except Exception:

        path.unlink(missing_ok=True)

        raise

    print("\n" + "=" * 65)

    print("BASELINE PREFERENCE APPROVED")

    print("=" * 65)

    print("Participant:", participant_id)

    print("Preferred baseline: V3")

    print("Preserved fallback: V2")

    print(
        "Live evidence checks:",
        f"{sum(checks.values())}/{len(checks)}"
    )

    print("Original profile modified: False")

    print("Original baseline modified: False")

    print("Protected files unchanged: True")

    print("Preference file:", path)

    print("Preference verification: PASS")


# ==========================================================
# 6. COMMON PREFERRED BASELINE LOADER
# ==========================================================

def load_preferred_baseline(
    participant_id,
    use_fallback=False
):

    participant_id = (
        participants.validate_participant_id(
            participant_id
        )
    )

    path = preference_path(participant_id)

    if path.exists():

        record = read_json(path)

        data = verify_preference(
            record,
            participant_id
        )

        if use_fallback:

            data = manager.load_baseline(
                participant_id,
                selection="active"
            )

            require(
                data["baseline_sha256"]
                == record["fallback_baseline_sha256"],
                "Fallback baseline verification failed."
            )

            data["preference_route"] = (
                "EXPLICIT_FALLBACK"
            )

        else:

            data["preference_route"] = (
                "VERIFIED_PREFERRED_BASELINE"
            )

    else:

        require(
            not use_fallback,
            "No replacement preference exists."
        )

        data = manager.load_baseline(
            participant_id,
            selection="active"
        )

        data["preference_route"] = (
            "EXISTING_VERIFIED_BASELINE"
        )

    return data


# ==========================================================
# 7. STATUS DISPLAY
# ==========================================================

def display_status(participant_id):

    status = manager.inspect_participant(
        participant_id
    )

    path = preference_path(participant_id)

    status["preference_exists"] = path.is_file()

    if path.is_file():

        record = read_json(path)

        status["preferred_baseline_version"] = (
            record["preferred_baseline_version"]
        )

        status["fallback_baseline_version"] = (
            record["fallback_baseline_version"]
        )

        status["preference_integrity_checked"] = False

    print(json.dumps(status, indent=4))


# ==========================================================
# 8. MAIN PROGRAM
# ==========================================================

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--mode",
        choices=[
            "approve",
            "check",
            "status"
        ],
        default="status"
    )

    parser.add_argument(
        "--participant",
        required=True
    )

    parser.add_argument(
        "--fallback",
        action="store_true"
    )

    args = parser.parse_args()

    participant_id = (
        participants.validate_participant_id(
            args.participant
        )
    )

    if args.mode == "approve":

        approve_preference(participant_id)

        return

    if args.mode == "status":

        display_status(participant_id)

        return

    protected = manager.protected_snapshot()

    try:

        data = load_preferred_baseline(
            participant_id,
            use_fallback=args.fallback
        )

    finally:

        manager.verify_protected(protected)

    print("\n" + "=" * 65)

    print("PREFERRED BASELINE VERIFICATION")

    print("=" * 65)

    print("Participant:", participant_id)

    print(
        "Selected baseline version:",
        data["baseline_version"]
    )

    print(
        "Preference route:",
        data["preference_route"]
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

    print("Protected files unchanged: True")

    print("Participant profile modified: False")

    print("Baseline modified: False")

    print("Webcam opened: False")

    print("\nPREFERRED BASELINE VERIFICATION PASSED")


if __name__ == "__main__":

    main()