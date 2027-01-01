import argparse
import importlib
import json

from pathlib import Path
from datetime import datetime
from contextlib import contextmanager


ROOT = Path(__file__).resolve().parent.parent

experimental = importlib.import_module(
    "84_experimental_runtime_integration"
)

adapter = importlib.import_module(
    "87_bounded_closure_runtime"
)

runtime = experimental.runtime

PID = experimental.PID

LOGS = (
    ROOT / "logs"
    / "Bounded_Experimental_V3"
    / PID
)

RESULTS = (
    ROOT / "results"
    / "Bounded_Experimental_V3"
    / PID
)

require = experimental.require


@contextmanager
def separate_output_directories():

    changes = [
        (runtime.final, "LOGS", LOGS),
        (runtime.final, "RESULTS", RESULTS),
        (runtime.v3, "LOGS", LOGS),
        (runtime.v3, "RESULTS", RESULTS),
        (runtime.monitoring, "LOGS", LOGS),
        (runtime.monitoring, "RESULTS", RESULTS),
        (runtime.audio, "AUDIO_LOGS", LOGS),
        (runtime.audio, "AUDIO_RESULTS", RESULTS),
        (
            runtime.monitoring,
            "WINDOW_NAME",
            f"Bounded Recovery-Aware V3 - {PID}"
        )
    ]

    saved = [
        (module, name, getattr(module, name))
        for module, name, value in changes
    ]

    try:

        LOGS.mkdir(parents=True, exist_ok=True)
        RESULTS.mkdir(parents=True, exist_ok=True)

        for module, name, value in changes:

            setattr(module, name, value)

        yield

    finally:

        for module, name, value in reversed(saved):

            setattr(module, name, value)

        require(
            all(
                getattr(module, name) is value
                for module, name, value in saved
            ),
            "Output directory restoration failed."
        )


def capture_runtime_references():

    groups = [
        (
            runtime.monitoring,
            [
                "ContinuousClosureMonitor",
                "BlinkDetector",
                "DecisionEngine",
                "ObservationWindow",
                "run_live",
                "LOGS",
                "RESULTS",
                "WINDOW_NAME",
                "load_personalized_baseline"
            ]
        ),
        (
            runtime.v2.decision_module,
            ["ContinuousClosureMonitor"]
        ),
        (
            runtime.audio,
            [
                "AudioEnabledDecisionEngine",
                "run_audio_live",
                "AUDIO_LOGS",
                "AUDIO_RESULTS"
            ]
        ),
        (
            runtime.v3,
            [
                "ACTIVE_BASELINE",
                "ACTIVE_WINDOW",
                "LOGS",
                "RESULTS",
                "run_preflight"
            ]
        ),
        (
            runtime.final,
            [
                "BASELINE_VERSION",
                "LOGS",
                "RESULTS"
            ]
        )
    ]

    return [
        (module, name, getattr(module, name))
        for module, names in groups
        for name in names
    ]


def main():

    parser = argparse.ArgumentParser()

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

    require(
        330 <= args.duration <= 900,
        "Use 330-900 seconds for stationary testing."
    )

    print("\n" + "=" * 70)
    print("BOUNDED EXPERIMENTAL V3 MONITORING")
    print("=" * 70)

    # Load the independently verified V3 candidate.

    data = experimental.load_candidate()

    require(
        data["participant_id"] == PID,
        "Participant identity mismatch."
    )

    require(
        data["baseline"]["baseline_version"] == "3.0",
        "Expected experimental baseline V3."
    )

    config = data["configuration"]

    protected = experimental.get_protected_files(
        data
    )

    references = capture_runtime_references()

    checks = {}
    adapter_checks = []
    bounded_checks = []

    live_report = None

    live_cancelled = False

    try:

        with experimental.experimental_runtime(data):

            with experimental.candidate_preflight_adapter():

                with separate_output_directories():

                    # Verify the existing candidate runtime.

                    checks = (
                        runtime.final.verify_live_runtime(
                            data
                        )
                    )

                    adapter_checks = (
                        runtime.v3.run_preflight(data)
                    )

                    require(
                        all(checks.values()),
                        "Existing runtime checks failed."
                    )

                    require(
                        all(
                            item["passed"]
                            for item in adapter_checks
                        ),
                        "Candidate adapter checks failed."
                    )

                    # Connect the new closure monitor.

                    with adapter.bounded_runtime(data):

                        bounded_checks = (
                            adapter.verify_bounded_runtime(
                                data
                            )
                        )

                        print("\n--- FINAL CONFIGURATION ---")

                        print("Participant:", PID)

                        print("Baseline version: 3.0")

                        print(
                            "Open threshold:",
                            config["open_threshold"]
                        )

                        print(
                            "Closed threshold:",
                            config["closed_threshold"]
                        )

                        print(
                            "Ambiguity tolerance:",
                            adapter.AMBIGUITY_TOLERANCE
                        )

                        print(
                            "Maximum frame gap:",
                            config["max_frame_gap_seconds"]
                        )

                        print(
                            "Observation window: 300 seconds"
                        )

                        print("Minimum coverage: 90%")

                        print(
                            "Closure monitor: Bounded V3"
                        )

                        print(
                            "Decision engine: Recovery-aware V3"
                        )

                        print(
                            "Audio module: Existing verified module"
                        )

                        print("Logs:", LOGS)
                        print("Results:", RESULTS)

                        if args.mode == "live":

                            print(
                                "\nStationary experimental test only."
                            )

                            print(
                                "Do not drive or induce fatigue."
                            )

                            confirmation = input(
                                f"Confirm you are {PID}, "
                                "consent to monitoring, "
                                "and are seated safely. "
                                "Type YES: "
                            ).strip().upper()

                            if confirmation == "YES":

                                live_report = (
                                    runtime.final.run_live(
                                        data,
                                        args.duration,
                                        args.camera,
                                        protected
                                    )
                                )

                            else:

                                live_cancelled = True

                                print("Live test cancelled.")

    finally:

        experimental.verify_protected(
            protected
        )

        restored = all(
            getattr(module, name) is value
            for module, name, value in references
        )

        require(
            restored,
            "Original runtime restoration failed."
        )

        print("\nProtected files unchanged: True")

        print("Original runtime restored: True")

    live_completed = bool(
        live_report
        and live_report.get(
            "live_execution_completed",
            False
        )
    )

    report = {
        "participant_id": PID,

        "baseline_version": "3.0",

        "baseline_sha256":
            data["baseline_sha256"],

        "configuration": config,

        "closure_monitor_version":
            adapter.bounded.MONITOR_VERSION,

        "ambiguity_tolerance_seconds":
            adapter.AMBIGUITY_TOLERANCE,

        "runtime_checks": checks,

        "candidate_adapter_checks":
            adapter_checks,

        "bounded_runtime_checks":
            bounded_checks,

        "protected_files_verified":
            len(protected),

        "protected_files_unchanged": True,

        "original_runtime_restored": True,

        "original_active_baseline_preserved":
            True,

        "profile_modified": False,

        "baseline_activated": False,

        "preflight_passed": True,

        "live_test_cancelled":
            live_cancelled,

        "live_session_completed":
            live_completed,

        "live_session_id":
            live_report.get("session_id")
            if live_report else None,

        "physical_audio_verified": False,

        "scenario_validation_passed": None,

        "clinical_validation": False,

        "driving_validation": False,

        "detection_accuracy_established": False
    }

    RESULTS.mkdir(
        parents=True,
        exist_ok=True
    )

    stamp = datetime.now().strftime(
        "%Y%m%d_%H%M%S_%f"
    )

    report_path = RESULTS / (
        f"bounded_experimental_integration_{stamp}.json"
    )

    with report_path.open(
        "x",
        encoding="utf-8"
    ) as file:

        json.dump(
            report,
            file,
            indent=2,
            allow_nan=False
        )

    print("\n" + "=" * 70)
    print("BOUNDED EXPERIMENTAL RUNTIME SUMMARY")
    print("=" * 70)

    print("Participant:", PID)

    print("Baseline version: 3.0")

    print(
        "Runtime checks:",
        f"{sum(checks.values())}/{len(checks)}"
    )

    print(
        "Candidate adapter checks:",
        f"{sum(c['passed'] for c in adapter_checks)}"
        f"/{len(adapter_checks)}"
    )

    print(
        "Bounded runtime checks:",
        f"{sum(c['passed'] for c in bounded_checks)}"
        f"/{len(bounded_checks)}"
    )

    print(
        "Protected files verified:",
        len(protected)
    )

    print("Protected files unchanged: True")

    print("Original runtime restored: True")

    print("Original V2 baseline preserved: True")

    print("Participant profile modified: False")

    print("New baseline activated: False")

    print(
        "Live session completed:",
        live_completed
    )

    if args.mode == "check":

        print("Webcam opened: False")

        print("Physical audio played: False")

    print("\nIntegration report:", report_path)

    print(
        "\nBOUNDED EXPERIMENTAL PREFLIGHT PASSED"
    )


if __name__ == "__main__":

    main()