
import argparse
import importlib
import json
import subprocess
import sys

from pathlib import Path


# ==================================================
# 1. PROJECT CONFIGURATION
# ==================================================

ROOT = Path(__file__).resolve().parent.parent

SRC = ROOT / "src"

RESULTS = ROOT / "results"

PROFILES = ROOT / "baseline" / "profiles"

APPLICATION_VERSION = "2.0"

existing = importlib.import_module(
    "92_final_application_launcher"
)

PROGRAMS = dict(existing.PROGRAMS)

PROGRAMS.update({

    93: "93_generalized_threshold_optimization.py",

    94: "94_generalized_baseline_compatibility.py",

    95: "95_generalized_baseline_generation.py",

    96: "96_generalized_baseline_verification.py",

    97: "97_generalized_runtime_integration.py"
})


# ==================================================
# 2. COMMON UTILITIES
# ==================================================

def read_json(path):

    return json.loads(
        Path(path).read_text(
            encoding="utf-8-sig"
        )
    )


def run_program(number, *args):

    path = SRC / PROGRAMS[number]

    if not path.is_file():

        print("Program missing:", path)

        return False

    print("\nExecuting:", path.name)

    try:

        result = subprocess.run(

            [
                sys.executable,
                str(path),
                *map(str, args)
            ],

            cwd=ROOT
        )

    except (OSError, KeyboardInterrupt) as exc:

        print("Execution interrupted:", exc)

        return False

    print(
        f"\nProgram {number} exit code:",
        result.returncode
    )

    if result.returncode != 0:

        print(
            "Operation failed. "
            "Review the verification output."
        )

        return False

    print(
        "Program returned successfully. "
        "Review its final verification summary."
    )

    return True


def select_ready_participant():

    pid = existing.select_participant()

    if not pid:

        return None

    profiles = existing.legacy.profiles()

    profile = profiles[pid]

    if not existing.legacy.ready(profile):

        print("\nParticipant baseline is not ready.")

        print(
            "Complete calibration, baseline recording "
            "and baseline activation first."
        )

        return None

    return pid


def select_item(items, heading):

    if not items:

        print("\nNo eligible records found.")

        return None

    print("\n" + heading)

    for number, item in enumerate(
        items, start=1
    ):

        print(
            f"{number}. {item['label']}"
        )

    raw = input(
        "\nSelect number (0 to cancel): "
    ).strip()

    if raw in ("", "0"):

        return None

    if not raw.isdigit():

        print("Invalid selection.")

        return None

    number = int(raw)

    if not 1 <= number <= len(items):

        print("Invalid selection.")

        return None

    return items[number - 1]


# ==================================================
# 3. DISCOVER EXISTING MONITORING SESSIONS
# ==================================================

def discover_monitoring_sessions(pid):

    sources = [

        "MultiParticipant_V3",

        "Common_Monitoring_V3",

        "Experimental_Baseline_V3",

        "Bounded_Experimental_V3"
    ]

    sessions = []

    for source in sources:

        directory = RESULTS / source / pid

        if not directory.is_dir():

            continue

        for path in sorted(
            directory.glob(
                "live_monitoring_summary_*.json"
            ),
            reverse=True
        ):

            try:

                report = read_json(path)

                sid = report["session_id"]

                if report["participant_id"] != pid:

                    continue

                if path.name != (
                    f"live_monitoring_summary_{sid}.json"
                ):

                    continue

                duration = float(
                    report["duration_seconds"]
                )

                if duration < 300:

                    continue

                sessions.append({

                    "session_id": sid,

                    "source": source,

                    "duration": duration,

                    "path": path,

                    "label": (
                        f"{sid} | "
                        f"{source} | "
                        f"{duration:.2f} seconds"
                    )
                })

            except (
                OSError,
                ValueError,
                KeyError,
                TypeError
            ):

                continue

    return sessions


# ==================================================
# 4. GENERALIZED THRESHOLD OPTIMIZATION
# ==================================================

def threshold_optimization():

    pid = select_ready_participant()

    if not pid:

        return

    print("\n===== THRESHOLD OPTIMIZATION =====")

    print("Participant:", pid)

    print(
        "Use an existing recording associated "
        "with the original baseline configuration."
    )

    sessions = discover_monitoring_sessions(pid)

    selected = select_item(
        sessions,
        "AVAILABLE MONITORING RECORDINGS"
    )

    if selected is None:

        return

    sid = selected["session_id"]

    print("\nSelected session:", sid)

    print("Source:", selected["source"])

    print(
        "Program 93 will verify recording "
        "and baseline compatibility."
    )

    run_program(

        93,

        "--participant", pid,

        "--session", sid
    )


# ==================================================
# 5. GENERALIZED REPORT DISCOVERY
# ==================================================

def discover_reports(
    pid,
    directory,
    pattern,
    required_status=None
):

    directory = Path(directory)

    items = []

    if not directory.is_dir():

        return items

    for path in sorted(
        directory.glob(pattern),
        reverse=True
    ):

        try:

            report = read_json(path)

            if report["participant_id"] != pid:

                continue

            status = report.get(
                "status",
                "GENERATED"
            )

            if (
                required_status is not None
                and status != required_status
            ):

                continue

            items.append({

                "path": path,

                "report": report,

                "label": (
                    f"{path.name} | {status}"
                )
            })

        except (
            OSError,
            ValueError,
            KeyError,
            TypeError
        ):

            continue

    return items


def select_optimization_report(pid):

    directory = (
        RESULTS
        / "Generalized_Optimization"
        / pid
    )

    items = discover_reports(

        pid,

        directory,

        "threshold_optimization_*.json",

        "CANDIDATE_REQUIRES_VERIFICATION"
    )

    return select_item(

        items,

        "ELIGIBLE OPTIMIZATION REPORTS"
    )


def select_compatibility_report(pid):

    directory = (
        RESULTS
        / "Generalized_Compatibility"
        / pid
    )

    items = discover_reports(

        pid,

        directory,

        "baseline_compatibility_*.json",

        "CANDIDATE_COMPATIBILITY_PASSED"
    )

    return select_item(

        items,

        "VERIFIED COMPATIBILITY REPORTS"
    )


def select_generation_report(pid):

    directory = (
        PROFILES
        / pid
        / "experimental_baselines"
    )

    items = discover_reports(

        pid,

        directory,

        "generation_report_*.json"
    )

    items = [

        item for item in items

        if item["report"].get(
            "baseline_version"
        ) == "3.0"

        and item["report"].get(
            "baseline_activated"
        ) is False
    ]

    return select_item(

        items,

        "EXPERIMENTAL BASELINE GENERATION REPORTS"
    )


def select_verification_report(pid):

    directory = (
        RESULTS
        / "Generalized_Verification"
        / pid
    )

    items = discover_reports(

        pid,

        directory,

        "independent_verification_*.json",

        "INDEPENDENT_VERIFICATION_PASSED"
    )

    return select_item(

        items,

        "INDEPENDENTLY VERIFIED BASELINES"
    )


# ==================================================
# 6. BASELINE COMPATIBILITY
# ==================================================

def baseline_compatibility():

    pid = select_ready_participant()

    if not pid:

        return

    selected = select_optimization_report(pid)

    if selected is None:

        print(
            "If the original configuration passes, "
            "baseline regeneration is not required."
        )

        return

    run_program(

        94,

        "--participant", pid,

        "--report", selected["path"]
    )


# ==================================================
# 7. OPTIMIZED BASELINE GENERATION
# ==================================================

def optimized_baseline_generation():

    pid = select_ready_participant()

    if not pid:

        return

    selected = select_compatibility_report(pid)

    if selected is None:

        return

    print(
        "\nA separate provisional baseline "
        "will be generated."
    )

    print("Existing baselines will be preserved.")

    print("Automatic activation: DISABLED")

    confirmation = input(

        "Generate experimental baseline? "
        "Type YES: "

    ).strip()

    if confirmation != "YES":

        print("Generation cancelled.")

        return

    run_program(

        95,

        "--participant", pid,

        "--report", selected["path"]
    )


# ==================================================
# 8. INDEPENDENT BASELINE VERIFICATION
# ==================================================

def independent_baseline_verification():

    pid = select_ready_participant()

    if not pid:

        return

    selected = select_generation_report(pid)

    if selected is None:

        return

    run_program(

        96,

        "--participant", pid,

        "--generation-report", selected["path"]
    )


# ==================================================
# 9. GENERALIZED RUNTIME PREFLIGHT
# ==================================================

def generalized_runtime_preflight():

    pid = select_ready_participant()

    if not pid:

        return

    selected = select_verification_report(pid)

    if selected is None:

        return

    print("\nRuntime preflight only.")

    print("Webcam will not be opened.")

    print("Experimental baseline will remain inactive.")

    run_program(

        97,

        "--participant", pid,

        "--verification-report", selected["path"]
    )


# ==================================================
# 10. GENERALIZED PROCESSING HISTORY
# ==================================================

def generalized_history():

    pid = existing.select_participant()

    if not pid:

        return

    sources = [

        (
            "Threshold optimization",

            RESULTS
            / "Generalized_Optimization"
            / pid,

            "threshold_optimization_*.json"
        ),

        (
            "Baseline compatibility",

            RESULTS
            / "Generalized_Compatibility"
            / pid,

            "baseline_compatibility_*.json"
        ),

        (
            "Experimental baseline generation",

            PROFILES
            / pid
            / "experimental_baselines",

            "generation_report_*.json"
        ),

        (
            "Independent baseline verification",

            RESULTS
            / "Generalized_Verification"
            / pid,

            "independent_verification_*.json"
        ),

        (
            "Runtime preflight",

            RESULTS
            / "Generalized_Runtime"
            / pid,

            "runtime_preflight_*.json"
        )
    ]

    print("\n===== GENERALIZED PROCESSING HISTORY =====")

    print("Participant:", pid)

    total = 0

    for label, directory, pattern in sources:

        records = discover_reports(

            pid,

            directory,

            pattern
        )

        print("\n" + "-" * 60)

        print(label)

        print("Reports:", len(records))

        for item in records:

            report = item["report"]

            print("\nFile:", item["path"].name)

            print(
                "Status:",
                report.get("status", "GENERATED")
            )

            print(
                "Baseline version:",
                report.get(
                    "baseline_version",
                    "Not specified"
                )
            )

            if "baseline_activated" in report:

                print(
                    "Baseline activated:",
                    report["baseline_activated"]
                )

            if "protected_files_unchanged" in report:

                print(
                    "Protected files unchanged:",
                    report["protected_files_unchanged"]
                )

            if "total_checks_passed" in report:

                print(
                    "Runtime checks passed:",
                    report["total_checks_passed"]
                )

            total += 1

    print("\nTotal generalized reports:", total)

    print(
        "Historical report status is not "
        "a fresh integrity verification."
    )

    print(
        "Runtime preflight does not establish "
        "live detection accuracy."
    )


# ==================================================
# 11. APPLICATION SELF-CHECK
# ==================================================

def application_check():

    print("=" * 65)

    print("GENERALIZED APPLICATION SELF-CHECK")

    print("=" * 65)

    checks = {}

    def check(name, condition):

        checks[name] = bool(condition)

        print(
            f"[{'PASS' if condition else 'FAIL'}] "
            f"{name}"
        )

    check(

        "Existing application self-check",

        existing.application_check()
    )

    for number in range(93, 98):

        filename = PROGRAMS[number]

        path = SRC / filename

        try:

            compile(

                path.read_bytes(),

                filename,

                "exec"
            )

            passed = True

        except (OSError, SyntaxError) as exc:

            print(exc)

            passed = False

        check(

            f"Generalized Program {number} compiles",

            passed
        )

    try:

        compile(

            Path(__file__).read_bytes(),

            __file__,

            "exec"
        )

        passed = True

    except (OSError, SyntaxError):

        passed = False

    check(

        "Generalized launcher compiles",

        passed
    )

    check(

        "Existing monitoring route preserved",

        PROGRAMS[91]
        == existing.PROGRAMS[91]
    )

    check(

        "Existing baseline preference route preserved",

        PROGRAMS[90]
        == existing.PROGRAMS[90]
    )

    check(

        "Participant directory available",

        PROFILES.is_dir()
    )

    check(

        "Pending participant blocked",

        not existing.legacy.ready({

            "participant_id": "P999",

            "baseline_status": "PENDING"
        })
    )

    check(

        "Generalized menu actions connected",

        all(

            callable(action)

            for action in [

                threshold_optimization,

                baseline_compatibility,

                optimized_baseline_generation,

                independent_baseline_verification,

                generalized_runtime_preflight,

                generalized_history
            ]
        )
    )

    print("\n===== GENERALIZED CHECK SUMMARY =====")

    print(
        "Checks:",
        f"{sum(checks.values())}/{len(checks)}"
    )

    print("All passed:", all(checks.values()))

    print("Webcam opened: NO")

    print("Experimental baseline activated: NO")

    print("Participant files modified: NO")

    return all(checks.values())


# ==================================================
# 12. FINAL APPLICATION MENU
# ==================================================

MENU = """
================================================================
       PERSONALIZED DROWSINESS DETECTION SYSTEM
              Multi-Participant Application V2.0
================================================================

 PARTICIPANT MANAGEMENT

  1. Register new participant
  2. View registered participants
  3. View participant status

 PERSONALIZED BASELINE CREATION

  4. Perform personalized eye calibration
  5. Perform controlled calibration validation
  6. Record personalized baseline session
  7. Verify baseline recording quality
  8. Generate and activate personalized baseline

 REAL-TIME MONITORING

  9. Start real-time personalized monitoring
 10. View monitoring session history

 SYSTEM VERIFICATION

 11. Perform existing storage audit
 12. Perform common monitoring preflight
 13. Verify preferred personalized baseline
 14. Run application self-check

 GENERALIZED THRESHOLD OPTIMIZATION

 15. Perform generalized threshold optimization
 16. Verify optimized baseline compatibility
 17. Generate optimized experimental baseline
 18. Independently verify optimized baseline
 19. Perform generalized runtime preflight
 20. View generalized processing history

  0. Exit application

================================================================
 Stationary experimental prototype only.
 Not validated for actual driving.
 Experimental candidates are not automatically activated.
================================================================
"""


# ==================================================
# 13. APPLICATION ENTRY POINT
# ==================================================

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

        "1": lambda: existing.run_program(24),

        "2": existing.show_participants,

        "3": existing.show_participant_status,

        "4": existing.calibration_menu,

        "5": existing.controlled_validation_menu,

        "6": existing.baseline_recording,

        "7": existing.baseline_quality,

        "8": existing.baseline_generation_menu,

        "9": existing.start_monitoring,

        "10": existing.show_history,

        "11": existing.storage_audit,

        "12": existing.monitoring_preflight,

        "13": existing.verify_preferred_baseline,

        "14": application_check,

        "15": threshold_optimization,

        "16": baseline_compatibility,

        "17": optimized_baseline_generation,

        "18": independent_baseline_verification,

        "19": generalized_runtime_preflight,

        "20": generalized_history
    }

    while True:

        print(MENU)

        choice = input(
            "Enter your choice: "
        ).strip()

        if choice == "0":

            print(
                "\nApplication closed successfully."
            )

            return 0

        action = actions.get(choice)

        if action is None:

            print("Invalid choice.")

            continue

        try:

            action()

        except (

            OSError,

            ValueError,

            RuntimeError,

            KeyError,

            TypeError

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


#python .\src\98_generalized_application_launcher.py