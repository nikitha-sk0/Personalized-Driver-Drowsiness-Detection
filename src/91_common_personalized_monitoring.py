import argparse
import importlib
import json

from pathlib import Path
from datetime import datetime
from contextlib import contextmanager, nullcontext


# ==========================================================
# 1. IMPORT VERIFIED COMPONENTS
# ==========================================================

runtime = importlib.import_module(
    "74_participant_v3_runtime"
)

live_adapter = importlib.import_module(
    "75_participant_live_monitoring"
)

experimental = importlib.import_module(
    "84_experimental_runtime_integration"
)

bounded = importlib.import_module(
    "87_bounded_closure_runtime"
)

preference = importlib.import_module(
    "90_baseline_preference_manager"
)

manager = importlib.import_module(
    "89_generalized_baseline_manager"
)

participants = importlib.import_module(
    "participant_manager"
)

ROOT = Path(__file__).resolve().parent.parent

VERSION = "1.0"


# ==========================================================
# 2. COMMON UTILITIES
# ==========================================================

def require(condition, message):

    if not condition:
        raise RuntimeError(message)


def timestamp_now():

    return datetime.now().strftime(
        "%Y%m%d_%H%M%S_%f"
    )


# ==========================================================
# 3. LOAD PERSONALIZED BASELINE
# ==========================================================

def prepare_participant(participant_id):

    data = preference.load_preferred_baseline(
        participant_id
    )

    data = dict(data)

    profile_path = participants.get_participant_paths(
        participant_id
    )["profile_path"].resolve()

    require(
        profile_path.is_file(),
        "Participant profile unavailable."
    )

    profile = json.loads(
        profile_path.read_text(
            encoding="utf-8-sig"
        )
    )

    require(
        profile == data["profile"],
        "Participant profile mismatch."
    )

    require(
        data["participant_id"] == participant_id,
        "Participant identity mismatch."
    )

    require(
        data["baseline_version"] in ["2.0", "3.0"],
        "Unsupported baseline version."
    )

    require(
        len(data["statistics"]) == 8,
        "Eight personalized parameters required."
    )

    data["participant_profile_path"] = str(
        profile_path
    )

    return data


# ==========================================================
# 4. PROTECT EXISTING PROJECT FILES
# ==========================================================

def protected_snapshot(data):

    protected = manager.protected_snapshot()

    protected = {
        Path(path): value
        for path, value in protected.items()
    }

    for path, value in data.get(
        "protected_files", {}
    ).items():

        protected[Path(path)] = value

    baseline_path = Path(
        data["baseline_path"]
    )

    protected[baseline_path] = (
        data["baseline_sha256"]
    )

    require(
        all(
            path.is_file()
            and runtime.digest(path) == value
            for path, value in protected.items()
        ),
        "Initial protected file verification failed."
    )

    return protected


# ==========================================================
# 5. SEPARATE PARTICIPANT OUTPUT DIRECTORIES
# ==========================================================

@contextmanager
def common_output_directories(participant_id):

    logs = (
        ROOT / "logs"
        / "Common_Monitoring_V3"
        / participant_id
    )

    results = (
        ROOT / "results"
        / "Common_Monitoring_V3"
        / participant_id
    )

    logs.mkdir(
        parents=True,
        exist_ok=True
    )

    results.mkdir(
        parents=True,
        exist_ok=True
    )

    changes = [

        (runtime.final, "LOGS", logs),
        (runtime.final, "RESULTS", results),

        (runtime.v3, "LOGS", logs),
        (runtime.v3, "RESULTS", results),

        (runtime.monitoring, "LOGS", logs),
        (runtime.monitoring, "RESULTS", results),

        (
            runtime.monitoring,
            "WINDOW_NAME",
            f"Personalized Monitoring - {participant_id}"
        ),

        (runtime.audio, "AUDIO_LOGS", logs),
        (runtime.audio, "AUDIO_RESULTS", results)
    ]

    saved = []

    try:

        for module, name, value in changes:

            require(
                hasattr(module, name),
                f"Missing runtime attribute: {name}"
            )

            saved.append(
                (module, name, getattr(module, name))
            )

            setattr(module, name, value)

        yield logs, results

    finally:

        for module, name, original in reversed(saved):

            setattr(module, name, original)


# ==========================================================
# 6. CAPTURE ORIGINAL RUNTIME REFERENCES
# ==========================================================

def capture_runtime_references():

    references = [

        (runtime.final, "BASELINE_VERSION"),
        (runtime.final, "LOGS"),
        (runtime.final, "RESULTS"),

        (runtime.v3, "ACTIVE_BASELINE"),
        (runtime.v3, "ACTIVE_WINDOW"),
        (runtime.v3, "run_preflight"),
        (runtime.v3, "LOGS"),
        (runtime.v3, "RESULTS"),

        (runtime.monitoring, "BlinkDetector"),
        (runtime.monitoring, "DecisionEngine"),
        (runtime.monitoring, "ObservationWindow"),
        (runtime.monitoring, "ContinuousClosureMonitor"),
        (runtime.monitoring, "run_live"),
        (runtime.monitoring, "LOGS"),
        (runtime.monitoring, "RESULTS"),
        (runtime.monitoring, "WINDOW_NAME"),

        (
            runtime.v2.decision_module,
            "ContinuousClosureMonitor"
        ),

        (runtime.audio, "AudioEnabledDecisionEngine"),
        (runtime.audio, "run_audio_live"),
        (runtime.audio, "AUDIO_LOGS"),
        (runtime.audio, "AUDIO_RESULTS")
    ]

    return [
        (module, name, getattr(module, name))
        for module, name in references
    ]


# ==========================================================
# 7. VERSION-AWARE RUNTIME
# ==========================================================

@contextmanager
def common_runtime(data):

    baseline_version = data["baseline_version"]

    original_version = (
        runtime.final.BASELINE_VERSION
    )

    version_adapter = (

        experimental.candidate_preflight_adapter()

        if baseline_version == "3.0"

        else nullcontext()
    )

    try:

        with runtime.runtime(data):

            runtime.final.BASELINE_VERSION = (
                baseline_version
            )

            with live_adapter.correct_profile_paths():

                with version_adapter:

                    with common_output_directories(
                        data["participant_id"]
                    ) as directories:

                        yield directories

    finally:

        runtime.final.BASELINE_VERSION = (
            original_version
        )


# ==========================================================
# 8. COMMON RUNTIME VERIFICATION
# ==========================================================

def verify_common_runtime(data):

    checks = runtime.final.verify_live_runtime(
        data
    )

    require(
        all(checks.values()),
        "Common runtime verification failed."
    )

    adapters = runtime.v3.run_preflight(
        data
    )

    require(
        all(
            item["passed"]
            for item in adapters
        ),
        "Runtime adapter verification failed."
    )

    return checks, adapters


# ==========================================================
# 9. SAVE COMMON MONITORING REPORT
# ==========================================================

def save_report(
    data,
    checks,
    adapters,
    bounded_checks,
    protected,
    live_report,
    results
):

    report = {

        "common_runtime_version": VERSION,

        "participant_id":
            data["participant_id"],

        "baseline_version":
            data["baseline_version"],

        "baseline_sha256":
            data["baseline_sha256"],

        "baseline_file":
            str(data["baseline_path"]),

        "preference_route":
            data["preference_route"],

        "configuration":
            data["configuration"],

        "closure_monitor":
            "BOUNDED_PERSONALIZED",

        "ambiguity_tolerance_seconds": 0.2,

        "decision_engine_version": "3.0",

        "historical_window_seconds": 300,

        "recent_window_seconds": 15,

        "runtime_checks": checks,

        "adapter_checks": adapters,

        "bounded_runtime_checks": bounded_checks,

        "protected_files_verified":
            len(protected),

        "protected_files_unchanged": True,

        "original_runtime_restored": True,

        "participant_profile_modified": False,

        "baseline_modified": False,

        "live_session_completed": bool(
            live_report
            and live_report["live_execution_completed"]
        ),

        "live_session_id": (
            live_report["session_id"]
            if live_report else None
        ),

        "scenario_validation_passed": None,

        "physical_audio_verified": False,

        "clinical_validation": False,

        "driving_validation": False,

        "detection_accuracy_established": False
    }

    path = (
        results
        / f"common_runtime_{timestamp_now()}.json"
    )

    with path.open(
        "x", encoding="utf-8"
    ) as file:

        json.dump(
            report,
            file,
            indent=4,
            allow_nan=False
        )

    return path


# ==========================================================
# 10. MAIN MONITORING PIPELINE
# ==========================================================

def run_monitoring(
    participant_id,
    mode="check",
    duration=360,
    camera=0
):

    require(
        mode in ["check", "live"],
        "Unsupported monitoring mode."
    )

    require(
        330 <= duration <= 900,
        "Use 330-900 seconds for stationary testing."
    )

    data = prepare_participant(
        participant_id
    )

    protected = protected_snapshot(data)

    references = capture_runtime_references()

    checks = {}

    adapters = []

    bounded_checks = None

    live_report = None

    results = None

    print("\n" + "=" * 65)

    print("COMMON PERSONALIZED MONITORING")

    print("=" * 65)

    try:

        with common_runtime(data) as directories:

            logs, results = directories

            checks, adapters = verify_common_runtime(
                data
            )

            with bounded.bounded_runtime(data):

                bounded_checks = (
                    bounded.verify_bounded_runtime(data)
                )

                # Support either a dictionary of checks
                # or a list of individual check records.

                if isinstance(bounded_checks, dict):

                    require(
                        len(bounded_checks) > 0
                        and all(bounded_checks.values()),
                        "Bounded runtime checks failed."
                    )

                elif isinstance(bounded_checks, list):

                    require(
                        len(bounded_checks) > 0
                        and all(
                            item["passed"]
                            for item in bounded_checks
                        ),
                        "Bounded runtime checks failed."
                    )

                else:

                    raise RuntimeError(
                        "Unexpected bounded verification result."
                    )

                print("\n--- PERSONALIZED CONFIGURATION ---")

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

                print("Closure monitor: Bounded")

                print("Decision engine: Recovery-aware V3")

                print("Observation window: 300 seconds")

                print("Minimum coverage: 90%")

                print("Logs:", logs)

                print("Results:", results)

                if mode == "live":

                    print(
                        "\nStationary, awake, "
                        "experimental monitoring only."
                    )

                    print(
                        "Do not drive or deliberately "
                        "induce fatigue."
                    )

                    confirmation = input(
                        f"Confirm you are {participant_id}, "
                        "consent to monitoring and are "
                        "seated safely. Type YES: "
                    ).strip().upper()

                    if confirmation == "YES":

                        live_report = runtime.final.run_live(
                            data,
                            duration,
                            camera,
                            protected
                        )

                    else:

                        print("Live monitoring cancelled.")

    finally:

        unchanged = all(
            path.is_file()
            and runtime.digest(path) == value
            for path, value in protected.items()
        )

        restored = all(
            getattr(module, name) is original
            for module, name, original in references
        )

        print("\nProtected files unchanged:", unchanged)

        print("Original runtime restored:", restored)

        require(
            unchanged and restored,
            "Integrity or runtime restoration failed."
        )

    report_path = save_report(
        data,
        checks,
        adapters,
        bounded_checks,
        protected,
        live_report,
        results
    )

    print("\n" + "=" * 65)

    print("COMMON MONITORING SUMMARY")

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
        "Runtime checks:",
        f"{sum(checks.values())}/{len(checks)}"
    )

    print(
        "Adapter checks:",
        f"{sum(c['passed'] for c in adapters)}/{len(adapters)}"
    )

    print(
        "Bounded runtime checks:",
        f"{len(bounded_checks)}/{len(bounded_checks)}"
    )

    print("Personalized parameters: 8/8")

    print("Protected files unchanged: True")

    print("Original runtime restored: True")

    print("Participant profile modified: False")

    print("Baseline modified: False")

    print(
        "Live session completed:",
        bool(
            live_report
            and live_report["live_execution_completed"]
        )
    )

    if mode == "check":

        print("Webcam opened: False")

        print("Physical audio played: False")

    if live_report:

        print(
            "Session ID:",
            live_report["session_id"]
        )

        print(
            "Valid frames:",
            live_report["valid_frames"]
        )

        print(
            "Statistics:",
            live_report["statistics_verification"]
        )

        print(
            "Audio statistics:",
            live_report["audio_report"]["audio_statistics"]
        )

        print(
            "Physical audio confirmation: Pending"
        )

    print("\nReport:", report_path)

    print("\nCOMMON MONITORING VERIFICATION PASSED")

    return live_report


# ==========================================================
# 11. COMMAND-LINE INTERFACE
# ==========================================================

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--participant"
    )

    parser.add_argument(
        "--mode",
        choices=["check", "live"],
        default="check"
    )

    parser.add_argument(
        "--duration",
        type=int,
        default=360
    )

    parser.add_argument(
        "--camera",
        type=int,
        default=0
    )

    args = parser.parse_args()

    if args.participant:

        participant_id = (
            participants.validate_participant_id(
                args.participant
            )
        )

    else:

        participant_id, _ = (
            participants.select_participant()
        )

    run_monitoring(
        participant_id,
        mode=args.mode,
        duration=args.duration,
        camera=args.camera
    )


if __name__ == "__main__":

    main()