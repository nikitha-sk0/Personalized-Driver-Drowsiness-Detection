"""
Unified personalized drowsiness detection application.

Stationary experimental prototype.
Not validated for actual driving.
"""

import argparse
import importlib
import json
import subprocess
import sys

from pathlib import Path


# ==========================================================
# 1. PROJECT CONFIGURATION
# ==========================================================

ROOT = Path(__file__).resolve().parent.parent

SRC = ROOT / "src"

PROFILES = ROOT / "baseline" / "profiles"

PREFERENCES = ROOT / "baseline" / "preferences"

APPLICATION_VERSION = "1.0"

legacy = importlib.import_module(
    "77_participant_system_launcher"
)

PROGRAMS = dict(legacy.PROGRAMS)

PROGRAMS.update({

    89: "89_generalized_baseline_manager.py",

    90: "90_baseline_preference_manager.py",

    91: "91_common_personalized_monitoring.py"
})


# ==========================================================
# 2. COMMON UTILITIES
# ==========================================================

def read_json(path):

    return json.loads(
        Path(path).read_text(
            encoding="utf-8-sig"
        )
    )


def run_program(
    number,
    *args,
    interactive_selection=False
):

    path = SRC / PROGRAMS[number]

    if not path.is_file():

        print("Missing program:", path)

        return False

    if interactive_selection:

        print(
            "\nSelect the intended participant "
            "inside the existing program."
        )

        print(
            "Its consent and verification "
            "checks remain authoritative."
        )

    print("\nExecuting:", path.name)

    try:

        result = subprocess.run(

            [
                sys.executable,
                str(path),
                *args
            ],

            cwd=ROOT
        )

    except (OSError, KeyboardInterrupt) as exc:

        print("Program interrupted:", exc)

        return False

    print(
        f"\nProgram {number} exit code:",
        result.returncode
    )

    if result.returncode != 0:

        print(
            "Program failed or was interrupted. "
            "Review the output before continuing."
        )

        return False

    print(
        "Program returned successfully. "
        "Review its verification summary."
    )

    return True


# ==========================================================
# 3. PARTICIPANT STATUS
# ==========================================================

def baseline_preference(participant_id, profile):

    path = PREFERENCES / f"{participant_id}.json"

    if path.is_file():

        try:

            record = read_json(path)

            if record["participant_id"] != participant_id:

                raise ValueError(
                    "Preference identity mismatch"
                )

            if record["approval_authorized"] is not True:

                raise ValueError(
                    "Preference authorization missing"
                )

            return (

                f"V{record['preferred_baseline_version']} "

                "(preferred; verification required)"
            )

        except (
            OSError,
            ValueError,
            KeyError,
            TypeError
        ):

            return "PREFERENCE VERIFICATION REQUIRED"

    if legacy.ready(profile):

        return (

            f"V{profile.get('baseline_version', '2.0')} "

            "(existing baseline)"
        )

    return "NOT READY"


def show_participants():

    data = legacy.profiles()

    print("\n===== REGISTERED PARTICIPANTS =====")

    if not data:

        print("No registered participants.")

        return data

    for pid, profile in data.items():

        print("\nParticipant:", pid)

        print(
            "Calibration:",
            profile.get(
                "calibration_status",
                "PENDING"
            )
        )

        print(
            "Baseline:",
            profile.get(
                "baseline_status",
                "PENDING"
            )
        )

        print(
            "Accepted sessions:",
            f"{profile.get('completed_sessions', 0)}/"
            f"{profile.get('required_sessions', 3)}"
        )

        print(
            "Monitoring baseline:",
            baseline_preference(pid, profile)
        )

        print(
            "Monitoring readiness:",
            "AVAILABLE FOR VERIFICATION"
            if legacy.ready(profile)
            else "ONBOARDING REQUIRED"
        )

    return data


def select_participant():

    data = show_participants()

    if not data:

        return None

    pid = input(
        "\nParticipant ID (blank to cancel): "
    ).strip().upper()

    if not pid:

        return None

    if pid not in data:

        print("Invalid or unregistered participant.")

        return None

    return pid


def show_participant_status():

    pid = select_participant()

    if not pid:

        return

    profile = legacy.profiles()[pid]

    print("\n===== PARTICIPANT STATUS =====")

    print(json.dumps(profile, indent=4))

    print("\n===== BASELINE PREFERENCE =====")

    run_program(
        90,
        "--mode", "status",
        "--participant", pid
    )


# ==========================================================
# 4. PARTICIPANT ONBOARDING
# ==========================================================

def calibration_menu():

    print("\n===== PERSONALIZED CALIBRATION =====")

    print("1. Record eye calibration")

    print("2. Link calibration to participant")

    print("0. Return")

    choice = input("Step: ").strip()

    options = {

        "1": 63,

        "2": 64
    }

    if choice in options:

        run_program(
            options[choice],
            interactive_selection=True
        )

    elif choice not in ("", "0"):

        print("Invalid choice.")


def controlled_validation_menu():

    print("\n===== CALIBRATION VALIDATION =====")

    print("1. Record controlled eye test")

    print("2. Validate controlled recording")

    print("3. Analyze personalized thresholds")

    print("4. Verify calibration readiness")

    print("5. Approve experimental baseline recording")

    print("0. Return")

    choice = input("Step: ").strip()

    options = {

        "1": 65,

        "2": 66,

        "3": 67,

        "4": 68,

        "5": 69
    }

    if choice in options:

        run_program(
            options[choice],
            interactive_selection=True
        )

    elif choice not in ("", "0"):

        print("Invalid choice.")


def baseline_recording():

    print("\n===== BASELINE RECORDING =====")

    print("Required sessions: 3")

    print("Duration per session: 300 seconds")

    print("Remain seated, awake and alert.")

    print("Blink naturally.")

    print("Do not deliberately induce fatigue.")

    run_program(
        70,
        "--mode", "record",
        interactive_selection=True
    )


def baseline_quality():

    print("\n===== BASELINE QUALITY VERIFICATION =====")

    run_program(
        71,
        interactive_selection=True
    )


def baseline_generation_menu():

    print("\n===== PERSONALIZED BASELINE =====")

    print("1. Generate personalized baseline")

    print("2. Independently verify and activate baseline")

    print("0. Return")

    choice = input("Step: ").strip()

    options = {

        "1": 72,

        "2": 73
    }

    if choice in options:

        run_program(
            options[choice],
            interactive_selection=True
        )

    elif choice not in ("", "0"):

        print("Invalid choice.")


# ==========================================================
# 5. COMMON LIVE MONITORING
# ==========================================================

def start_monitoring():

    pid = select_participant()

    if not pid:

        return

    profile = legacy.profiles()[pid]

    if not legacy.ready(profile):

        print("\nBaseline not ready.")

        print(
            "Complete registration, calibration, "
            "baseline recording and activation first."
        )

        return

    print("\n===== PERSONALIZED MONITORING =====")

    print("Participant:", pid)

    print(
        "Baseline:",
        baseline_preference(pid, profile)
    )

    print(
        "The verified baseline will be "
        "selected automatically."
    )

    print("Observation window: 300 seconds")

    print("Immediate closure monitoring: Enabled")

    print("Stationary experimental use only.")

    print("Do not use while driving.")

    raw = input(
        "\nMonitoring duration seconds [360]: "
    ).strip() or "360"

    if not raw.isdigit():

        print("Enter a valid integer duration.")

        return

    duration = int(raw)

    if not 330 <= duration <= 900:

        print("Duration must be 330-900 seconds.")

        return

    run_program(

        91,

        "--mode", "live",

        "--participant", pid,

        "--duration", str(duration)
    )


# ==========================================================
# 6. MONITORING SESSION HISTORY
# ==========================================================

def show_history():

    pid = select_participant()

    if not pid:

        return

    sources = {

        "Common application":
            "Common_Monitoring_V3",

        "Previous dynamic monitoring":
            "MultiParticipant_V3",

        "Bounded experimental monitoring":
            "Bounded_Experimental_V3",

        "Earlier experimental monitoring":
            "Experimental_Baseline_V3"
    }

    count = 0

    print("\n===== MONITORING SESSION HISTORY =====")

    print("Participant:", pid)

    for label, folder in sources.items():

        directory = ROOT / "results" / folder / pid

        if not directory.is_dir():

            continue

        for path in sorted(
            directory.glob("final_v3_session_*.json")
        ):

            try:

                report = read_json(path)

                sid = report["session_id"]

                if report["participant_id"] != pid:

                    raise ValueError(
                        "Participant ownership mismatch"
                    )

                if path.name != f"final_v3_session_{sid}.json":

                    raise ValueError(
                        "Session identity mismatch"
                    )

                summary_path = (

                    directory

                    / f"live_monitoring_summary_{sid}.json"
                )

                summary = read_json(summary_path)

                if (

                    summary["participant_id"] != pid

                    or summary["session_id"] != sid
                ):

                    raise ValueError(
                        "Monitoring summary mismatch"
                    )

                audio = report.get(
                    "audio_report", {}
                ).get(
                    "audio_statistics", {}
                )

                statistics = report.get(
                    "statistics_verification", {}
                )

                print("\n" + "-" * 55)

                print("Source:", label)

                print("Session:", sid)

                print(
                    "Baseline version:",
                    report.get("baseline_version")
                )

                print(
                    "Duration:",
                    report.get("duration_seconds")
                )

                print(
                    "Valid frames:",
                    report.get("valid_frames")
                )

                print(
                    "Statistical updates:",
                    statistics.get("statistical_updates")
                )

                print(
                    "Alert episodes:",
                    audio.get("alert_episodes")
                )

                print(
                    "Successful beep executions:",
                    audio.get("successful_beeps")
                )

                print(
                    "Failed beeps:",
                    audio.get("failed_beeps")
                )

                count += 1

            except (
                OSError,
                ValueError,
                KeyError,
                TypeError,
                AttributeError
            ) as exc:

                print(
                    f"[SKIPPED] {path.name}: {exc}"
                )

    print("\nTotal recorded sessions:", count)

    print(
        "Historical experimental results "
        "are preserved separately."
    )

    print(
        "Recorded beep execution does not "
        "independently confirm physical sound."
    )


# ==========================================================
# 7. SYSTEM AUDIT
# ==========================================================

def storage_audit():

    print("\n===== EXISTING STORAGE AUDIT =====")

    print(
        "This audit verifies the original "
        "participant storage structure."
    )

    pid = input(
        "Participant ID or ALL [ALL]: "
    ).strip().upper() or "ALL"

    if pid != "ALL" and pid not in legacy.profiles():

        print("Unknown participant.")

        return

    run_program(
        76,
        "--participant", pid
    )


def monitoring_preflight():

    pid = select_participant()

    if not pid:

        return

    if not legacy.ready(
        legacy.profiles()[pid]
    ):

        print("Participant baseline is not ready.")

        return

    run_program(

        91,

        "--mode", "check",

        "--participant", pid
    )


def verify_preferred_baseline():

    pid = select_participant()

    if not pid:

        return

    run_program(

        90,

        "--mode", "check",

        "--participant", pid
    )


# ==========================================================
# 8. APPLICATION SELF-CHECK
# ==========================================================

def application_check():

    checks = {}

    def check(name, condition):

        checks[name] = bool(condition)

        print(

            f"[{'PASS' if condition else 'FAIL'}] "

            f"{name}"
        )

    print("\n===== FINAL APPLICATION SELF-CHECK =====")

    for number, filename in PROGRAMS.items():

        path = SRC / filename

        try:

            compile(
                path.read_bytes(),
                filename,
                "exec"
            )

            ok = True

        except (OSError, SyntaxError) as exc:

            print(exc)

            ok = False

        check(
            f"Program {number} exists and compiles",
            ok
        )

    check(
        "Application source compiles",
        bool(
            compile(
                Path(__file__).read_bytes(),
                __file__,
                "exec"
            )
        )
    )

    check(
        "Participant profiles directory exists",
        PROFILES.is_dir()
    )

    check(
        "Registered participant profiles readable",
        bool(legacy.profiles())
    )

    check(
        "Common monitoring route connected",
        PROGRAMS[91]
        == "91_common_personalized_monitoring.py"
    )

    check(
        "Preferred baseline route connected",
        PROGRAMS[90]
        == "90_baseline_preference_manager.py"
    )

    check(
        "Unregistered participant blocked",
        not legacy.ready({})
    )

    check(
        "Pending baseline blocked",
        not legacy.ready({
            "participant_id": "P999",
            "baseline_status": "PENDING"
        })
    )

    check(
        "Unactivated dynamic baseline blocked",
        not legacy.ready({
            "participant_id": "P999",
            "baseline_status": "GENERATED_PROVISIONAL",
            "baseline_file": "example.json"
        })
    )

    check(
        "Activated dynamic baseline recognized",
        legacy.ready({
            "participant_id": "P999",
            "baseline_status": "GENERATED_PROVISIONAL",
            "baseline_file": "example.json",
            "baseline_activated": True
        })
    )

    show_participants()

    print("\n===== APPLICATION CHECK SUMMARY =====")

    print(
        "Checks:",
        f"{sum(checks.values())}/{len(checks)}"
    )

    print(
        "All passed:",
        all(checks.values())
    )

    print("Webcam opened: False")

    print("Participant files modified: False")

    print(
        "Interactive workflows require "
        "separate validation."
    )

    return all(checks.values())


# ==========================================================
# 9. FINAL APPLICATION MENU
# ==========================================================

MENU = """
================================================================
       PERSONALIZED DROWSINESS DETECTION SYSTEM
             Multi-Participant Application V1.0
================================================================

 1. Register new participant
 2. View registered participants
 3. View participant status

 4. Perform personalized eye calibration
 5. Perform controlled calibration validation

 6. Record personalized baseline session
 7. Verify baseline recording quality
 8. Generate and activate personalized baseline

 9. Start real-time personalized monitoring
10. View monitoring session history

11. Perform existing storage audit
12. Perform common monitoring preflight
13. Verify preferred personalized baseline
14. Run application self-check

 0. Exit application

================================================================
Stationary experimental prototype only.
Not validated for actual driving.
================================================================
"""


# ==========================================================
# 10. APPLICATION ENTRY POINT
# ==========================================================

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--check",
        action="store_true"
    )

    args = parser.parse_args()

    if args.check:

        return 0 if application_check() else 1

    actions = {

        "1": lambda: run_program(24),

        "2": show_participants,

        "3": show_participant_status,

        "4": calibration_menu,

        "5": controlled_validation_menu,

        "6": baseline_recording,

        "7": baseline_quality,

        "8": baseline_generation_menu,

        "9": start_monitoring,

        "10": show_history,

        "11": storage_audit,

        "12": monitoring_preflight,

        "13": verify_preferred_baseline,

        "14": application_check
    }

    while True:

        print(MENU)

        choice = input(
            "Enter your choice: "
        ).strip()

        if choice == "0":

            print("\nApplication closed successfully.")

            return 0

        action = actions.get(choice)

        if action is None:

            print("Invalid choice. Try again.")

            continue

        try:

            action()

        except (
            OSError,
            ValueError,
            RuntimeError,
            KeyError
        ) as exc:

            print("\nOperation failed:", exc)

            print(
                "Review the error before continuing."
            )

        input(
            "\nPress ENTER to return to the main menu..."
        )


if __name__ == "__main__":

    try:

        sys.exit(main())

    except (KeyboardInterrupt, EOFError):

        print("\nApplication closed.")

        sys.exit(0)