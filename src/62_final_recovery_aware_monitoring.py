
import argparse
import hashlib
import importlib
import inspect
import json

from datetime import datetime
from pathlib import Path


# ==========================================================
# 1. PROJECT CONFIGURATION
# ==========================================================

PROJECT = Path(__file__).resolve().parents[1]

PARTICIPANT_ID = "P001"

SYSTEM_VERSION = "3.0"

BASELINE_VERSION = "2.0"

DETECTOR_VERSION = "2.0"

DECISION_ENGINE_VERSION = "3.0"

LOGS = PROJECT / "logs" / "Final_V3"

RESULTS = PROJECT / "results" / "Final_V3"


# ==========================================================
# 2. IMPORT VERIFIED MODULES
# ==========================================================

integration = importlib.import_module(
    "61_recovery_aware_runtime_integration"
)

monitoring = importlib.import_module(
    "43_realtime_personalized_monitoring"
)

audio_integration = importlib.import_module(
    "49_realtime_audio_integration"
)

baseline_loader = importlib.import_module(
    "54_refined_baseline_loading"
)

recovery_engine = importlib.import_module(
    "57_recovery_aware_decision_engine"
)

refined_detector = importlib.import_module(
    "50_refined_blink_detector"
)


# ==========================================================
# 3. GENERAL UTILITIES
# ==========================================================

def require(condition, message):

    if not condition:

        raise AssertionError(message)


def file_hash(path):

    return hashlib.sha256(
        Path(path).read_bytes()
    ).hexdigest()


def read_json(path):

    with open(
        path,
        encoding="utf-8"
    ) as file:

        return json.load(file)


def write_json(path, data):

    temporary_path = path.with_suffix(
        path.suffix + ".tmp"
    )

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


def read_jsonl(path):

    with open(
        path,
        encoding="utf-8"
    ) as file:

        return [

            json.loads(line)

            for line in file

            if line.strip()

        ]


# ==========================================================
# 4. PROTECTED FILE VERIFICATION
# ==========================================================

def get_protected_files(baseline):

    baseline_path = Path(
        baseline["baseline_path"]
    )

    files = [

        baseline_path,

        baseline_path.parent / "profile.json",

        Path(integration.__file__),

        Path(monitoring.__file__),

        Path(audio_integration.__file__),

        Path(baseline_loader.__file__),

        Path(recovery_engine.__file__),

        Path(refined_detector.__file__)

    ]

    return {

        str(path): file_hash(path)

        for path in files

    }


def verify_protected_files(hashes):

    return all(

        Path(path).is_file()

        and file_hash(path) == expected

        for path, expected in hashes.items()

    )


# ==========================================================
# 5. VERIFY PROGRAM 61 REPORT
# ==========================================================

def verify_integration_report():

    reports = sorted(

        RESULTS.glob(
            "runtime_integration_preflight_P001_*.json"
        ),

        reverse=True

    )

    require(

        bool(reports),

        "Program 61 preflight report missing."

    )

    report_path = reports[0]

    report = read_json(report_path)

    require(

        report.get("participant_id")
        == PARTICIPANT_ID,

        "Incorrect preflight participant."

    )

    require(

        report.get("system_version")
        == SYSTEM_VERSION,

        "Incorrect preflight system version."

    )

    require(

        report.get("runtime_preflight_passed")
        is True,

        "Program 61 preflight did not pass."

    )

    require(

        report.get("passed_checks") == 19

        and report.get("failed_checks") == 0,

        "Program 61 checks incomplete."

    )

    require(

        report.get("protected_files_unchanged")
        is True,

        "Protected file verification failed."

    )

    return report_path


# ==========================================================
# 6. LIVE RUNTIME PREFLIGHT
# ==========================================================

def verify_live_runtime(baseline):

    configuration = baseline["configuration"]

    checks = {

        "participant_verified":

            baseline["participant_id"]
            == PARTICIPANT_ID,

        "baseline_version_verified":

            baseline["baseline"]["baseline_version"]
            == BASELINE_VERSION,

        "eight_parameters_available":

            len(baseline["statistics"]) == 8,

        "historical_window_verified":

            baseline["reference_duration_seconds"]
            == 300,

        "recent_window_verified":

            integration.RECENT_WINDOW_SECONDS
            == 15.0,

        "statistical_update_interval_verified":

            monitoring.UPDATE_INTERVAL == 5.0,

        "blink_detector_connected":

            monitoring.BlinkDetector
            is refined_detector.BlinkDetector,

        "blink_detector_version_verified":

            refined_detector.DETECTOR_VERSION
            == DETECTOR_VERSION,

        "recovery_window_connected":

            monitoring.ObservationWindow
            is integration.RecoveryObservationWindow,

        "recovery_decision_engine_connected":

            monitoring.DecisionEngine
            is integration.RecoveryAudioDecisionEngine,

        "recovery_engine_inheritance_verified":

            issubclass(

                integration.RecoveryAudioDecisionEngine,

                recovery_engine.DecisionEngine

            ),

        "audio_engine_connected":

            audio_integration.AudioEnabledDecisionEngine
            is integration.RecoveryAudioDecisionEngine,

        "active_baseline_connected":

            integration.ACTIVE_BASELINE is baseline,

        "threshold_order_verified":

            0 < configuration["closed_threshold"]
            < configuration["open_threshold"],

        "log_directory_verified":

            monitoring.LOGS
            == audio_integration.AUDIO_LOGS
            == LOGS,

        "results_directory_verified":

            monitoring.RESULTS
            == audio_integration.AUDIO_RESULTS
            == RESULTS

    }

    # Verify the existing audio runner interface
    # without executing the webcam.

    try:

        inspect.signature(

            audio_integration.run_audio_live

        ).bind(

            baseline,

            60,

            0

        )

        checks["audio_runner_interface_verified"] = True

    except TypeError:

        checks["audio_runner_interface_verified"] = False

    print("\n--- FINAL V3 RUNTIME CHECKS ---")

    for name, passed in checks.items():

        print(
            f"[{'PASS' if passed else 'FAIL'}] {name}"
        )

    require(

        all(checks.values()),

        "Final V3 runtime preflight failed."

    )

    return checks


# ==========================================================
# 7. VERIFY LIVE STATISTICAL EVIDENCE
# ==========================================================

def verify_statistics(summary):

    statistics_path = Path(
        summary["statistics_file"]
    )

    records = read_jsonl(
        statistics_path
    )

    require(

        len(records)
        == summary["statistical_updates"],

        "Statistical update count mismatch."

    )

    verified_updates = 0

    statistical_alerts = 0

    statistical_warnings = 0

    for record in records:

        decision = record["statistical_decision"]

        require(

            decision.get("decision_engine_version")
            == DECISION_ENGINE_VERSION,

            "Non-V3 statistical decision detected."

        )

        recent = decision.get(
            "recent_evidence"
        )

        require(

            isinstance(recent, dict),

            "Recent evidence missing from live update."

        )

        require(

            recent["timestamp_seconds"]
            == record["timestamp_seconds"],

            "Recent evidence timestamp mismatch."

        )

        require(

            recent["window_seconds"] == 15.0,

            "Incorrect recent evidence window."

        )

        require(

            0 <= recent["recent_coverage_percent"]
            <= 100,

            "Invalid recent measurement coverage."

        )

        verified_updates += 1

        if decision["status"] == "ALERT":

            statistical_alerts += 1

        elif decision["status"] == "WARNING":

            statistical_warnings += 1

    return {

        "statistical_updates": len(records),

        "verified_v3_updates": verified_updates,

        "statistical_alert_updates":
            statistical_alerts,

        "statistical_warning_updates":
            statistical_warnings,

        "recent_evidence_verified":

            verified_updates > 0

            and verified_updates == len(records)

    }


# ==========================================================
# 8. FINAL LIVE SESSION REPORT
# ==========================================================

def finalize_live_session(
    summary_path,
    baseline,
    protected_hashes
):

    summary = read_json(summary_path)

    session_id = summary["session_id"]

    require(

        summary["participant_id"]
        == PARTICIPANT_ID,

        "Incorrect live participant."

    )

    statistics = verify_statistics(
        summary
    )

    audio_path = (

        RESULTS

        / f"audio_integration_summary_{session_id}.json"

    )

    require(

        audio_path.is_file(),

        "Audio integration summary missing."

    )

    audio_report = read_json(audio_path)

    protected_unchanged = (
        verify_protected_files(protected_hashes)
    )

    require(

        protected_unchanged,

        "Protected files changed during live monitoring."

    )

    require(

        summary["baseline_unchanged"],

        "Baseline changed during live monitoring."

    )

    require(

        summary["profile_unchanged"],

        "Participant profile changed."

    )

    report = {

        "session_id": session_id,

        "participant_id": PARTICIPANT_ID,

        "system_version": SYSTEM_VERSION,

        "baseline_version": BASELINE_VERSION,

        "blink_detector_version": DETECTOR_VERSION,

        "decision_engine_version":
            DECISION_ENGINE_VERSION,

        "historical_window_seconds": 300,

        "recent_window_seconds": 15,

        "statistical_update_interval_seconds": 5,

        "baseline_file":
            str(baseline["baseline_path"]),

        "baseline_sha256":
            file_hash(baseline["baseline_path"]),

        "configuration":
            baseline["configuration"],

        "duration_seconds":
            summary["duration_seconds"],

        "stop_reason":
            summary["stop_reason"],

        "total_frames":
            summary["total_frames"],

        "valid_frames":
            summary["valid_frames"],

        "valid_frame_percentage":
            summary["valid_frame_percentage"],

        "duplicate_frames":
            summary["duplicate_frames"],

        "complete_events":
            summary["complete_events"],

        "rejected_events":
            summary["rejected_events"],

        "status_frame_counts":
            summary["status_frame_counts"],

        "statistics_verification":
            statistics,

        "audio_report":
            audio_report,

        "protected_files_unchanged":
            protected_unchanged,

        "baseline_unchanged":
            summary["baseline_unchanged"],

        "profile_unchanged":
            summary["profile_unchanged"],

        "live_execution_completed":

            summary["stop_reason"]
            == "TARGET_DURATION_REACHED",

        "live_measurements_obtained":

            summary["valid_frames"] > 0,

        "scenario_validation_passed": None,

        "physical_audio_heard": None,

        "clinical_validation": False,

        "driving_validation": False,

        "measurement_method": "MediaPipe EAR",

        "frame_file":
            summary["frame_file"],

        "event_file":
            summary["event_file"],

        "decision_file":
            summary["decision_file"],

        "statistics_file":
            summary["statistics_file"],

        "original_live_summary":
            str(summary_path),

        "audio_summary":
            str(audio_path)

    }

    report_path = (

        RESULTS

        / f"final_v3_session_{session_id}.json"

    )

    write_json(
        report_path,
        report
    )

    print("\n" + "=" * 75)

    print("FINAL V3 LIVE SESSION SUMMARY")

    print("=" * 75)

    print("Participant:", PARTICIPANT_ID)

    print("System version:", SYSTEM_VERSION)

    print("Baseline version:", BASELINE_VERSION)

    print("Decision engine version:",
          DECISION_ENGINE_VERSION)

    print("Session:", session_id)

    print("Stop reason:", report["stop_reason"])

    print(
        f"Duration: {report['duration_seconds']:.2f}s"
    )

    print("Total frames:", report["total_frames"])

    print("Valid frames:", report["valid_frames"])

    print("Complete events:",
          report["complete_events"])

    print("Statistical updates:",
          statistics["statistical_updates"])

    print("Verified V3 updates:",
          statistics["verified_v3_updates"])

    print("Statistical ALERT updates:",
          statistics["statistical_alert_updates"])

    print("Recent evidence verified:",
          statistics["recent_evidence_verified"])

    print("Protected files unchanged:",
          protected_unchanged)

    print("Baseline unchanged:",
          report["baseline_unchanged"])

    print("Profile unchanged:",
          report["profile_unchanged"])

    print("\nAudio integration report:")

    print(
        json.dumps(
            audio_report,
            indent=2
        )
    )

    print("\nFinal V3 report saved:")

    print(report_path)

    print("\nLIVE SESSION REPORT COMPLETED")

    print("Scenario validation: PENDING")

    return report


# ==========================================================
# 9. EXECUTE LIVE MONITORING
# ==========================================================

def run_live(
    baseline,
    duration,
    camera_index,
    protected_hashes
):

    previous_summaries = set(

        RESULTS.glob(
            "live_monitoring_summary_*.json"
        )

    )

    print("\n" + "=" * 75)

    print("FINAL V3 LIVE MONITORING")

    print("=" * 75)

    print("Participant:", PARTICIPANT_ID)

    print("Target duration:", duration)

    print("Camera index:", camera_index)

    print("Decision engine: Recovery-aware V3")

    print("Audible alerts: Enabled")

    print("\nExperimental prototype only.")

    print("Do not use while driving.")

    print("Press Q or ESC to stop.")

    # Reuse the verified audio integration runner.
    # Program 61 has already connected the V3 engine
    # and recovery observation window.

    audio_integration.run_audio_live(

        baseline,

        duration,

        camera_index

    )

    new_summaries = (

        set(

            RESULTS.glob(
                "live_monitoring_summary_*.json"
            )

        )

        - previous_summaries

    )

    require(

        len(new_summaries) == 1,

        "Could not uniquely identify the new session."

    )

    summary_path = next(
        iter(new_summaries)
    )

    return finalize_live_session(

        summary_path,

        baseline,

        protected_hashes

    )


# ==========================================================
# 10. MAIN PROGRAM
# ==========================================================

def main():

    parser = argparse.ArgumentParser(

        description=(
            "Final recovery-aware monitoring V3"
        )

    )

    parser.add_argument(

        "--mode",

        choices=["preflight", "live"],

        default="preflight"

    )

    parser.add_argument(

        "--duration",

        type=int,

        default=60

    )

    parser.add_argument(

        "--camera",

        type=int,

        default=0

    )

    args = parser.parse_args()

    require(

        args.duration > 0,

        "Duration must be positive."

    )

    require(

        args.camera >= 0,

        "Camera index must be non-negative."

    )

    LOGS.mkdir(
        parents=True,
        exist_ok=True
    )

    RESULTS.mkdir(
        parents=True,
        exist_ok=True
    )

    print("=" * 75)

    print(
        "STAGE 18.7.5.3 - "
        "FINAL RECOVERY-AWARE MONITORING"
    )

    print("=" * 75)

    print("Participant:", PARTICIPANT_ID)

    print("System version:", SYSTEM_VERSION)

    print("Mode:", args.mode.upper())

    preflight_report = (
        verify_integration_report()
    )

    print("\nProgram 61 report verified:")

    print(preflight_report)

    baseline = (

        baseline_loader.load_personalized_baseline(

            PARTICIPANT_ID,

            verbose=False

        )

    )

    protected_hashes = (
        get_protected_files(baseline)
    )

    original_engine = monitoring.DecisionEngine

    original_window = monitoring.ObservationWindow

    original_audio_engine = (
        audio_integration.AudioEnabledDecisionEngine
    )

    checks = {}

    try:

        with integration.configure_v3_runtime(
            baseline
        ):

            checks = verify_live_runtime(
                baseline
            )

            # Repeat the integration tests using the
            # currently installed source code.

            adapter_checks = (
                integration.run_preflight(baseline)
            )

            require(

                all(

                    item["passed"]

                    for item in adapter_checks

                ),

                "Current adapter verification failed."

            )

            if args.mode == "live":

                print(
                    "\nConfirm participant P001 is present,"
                    " has consented, and is seated safely."
                )

                confirmation = input(

                    "Type YES to start live monitoring: "

                ).strip().upper()

                if confirmation != "YES":

                    print("Live monitoring cancelled.")

                    return

                run_live(

                    baseline,

                    args.duration,

                    args.camera,

                    protected_hashes

                )

    finally:

        restored = (

            monitoring.DecisionEngine
            is original_engine

            and monitoring.ObservationWindow
            is original_window

            and audio_integration.AudioEnabledDecisionEngine
            is original_audio_engine

        )

        unchanged = verify_protected_files(
            protected_hashes
        )

        print("\nOriginal runtime restored:",
              restored)

        print("Protected files unchanged:",
              unchanged)

        require(

            restored,

            "Original runtime restoration failed."

        )

        require(

            unchanged,

            "Protected file integrity failed."

        )

    if args.mode == "preflight":

        timestamp = datetime.now().strftime(

            "%Y%m%d_%H%M%S_%f"

        )

        report_path = (

            RESULTS

            / f"final_v3_preflight_{timestamp}.json"

        )

        report = {

            "participant_id": PARTICIPANT_ID,

            "system_version": SYSTEM_VERSION,

            "baseline_version": BASELINE_VERSION,

            "decision_engine_version":
                DECISION_ENGINE_VERSION,

            "checks": checks,

            "passed_checks":
                sum(checks.values()),

            "total_checks": len(checks),

            "adapter_checks":
                adapter_checks,

            "original_runtime_restored":
                restored,

            "protected_files_unchanged":
                unchanged,

            "preflight_passed": True,

            "live_runtime_verified": False,

            "physical_audio_verified": False,

            "clinical_validation": False,

            "driving_validation": False

        }

        write_json(
            report_path,
            report
        )

        print("\n" + "=" * 75)

        print("FINAL V3 PREFLIGHT SUMMARY")

        print("=" * 75)

        print(
            f"Runtime checks: "
            f"{sum(checks.values())}/{len(checks)}"
        )

        print(
            f"Adapter checks: "
            f"{sum(item['passed'] for item in adapter_checks)}"
            f"/{len(adapter_checks)}"
        )

        print("Webcam opened: False")

        print("Physical audio played: False")

        print("Protected files unchanged:",
              unchanged)

        print("\nReport saved:")

        print(report_path)

        print("\nFINAL V3 PREFLIGHT PASSED")

        print(
            "NEXT STEP: Controlled live verification."
        )


if __name__ == "__main__":

    main()
#python src/62_final_recovery_aware_monitoring.py --mode preflight

#python src/62_final_recovery_aware_monitoring.py --mode live --duration 60
#12
#explorer.exe .\results\Final_V3