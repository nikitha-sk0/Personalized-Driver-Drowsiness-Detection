
"""Experimental P002 baseline V3 runtime integration."""

import argparse
import importlib
import json

from pathlib import Path
from datetime import datetime
from contextlib import contextmanager


ROOT = Path(__file__).resolve().parents[1]

PID = "P002"

PROFILE_DIR = ROOT / "baseline" / "profiles" / PID

PROFILE_FILE = PROFILE_DIR / "profile.json"

BASELINE_FILE = (
    PROFILE_DIR
    / "generated_baselines"
    / "personalized_baseline_v3.json"
)

GENERATION_REPORT = (
    PROFILE_DIR
    / "generated_baselines"
    / "compatible_baseline_generation_20261216_001803_034398.json"
)

VERIFICATION_REPORT = (
    ROOT
    / "results"
    / "Threshold_Compatibility"
    / PID
    / "independent_baseline_v3_verification_20261216_003417_116033.json"
)

RESULTS = (
    ROOT / "results" / "Experimental_Baseline_V3" / PID
)

LOGS = (
    ROOT / "logs" / "Experimental_Baseline_V3" / PID
)

runtime = importlib.import_module(
    "74_participant_v3_runtime"
)

live_module = importlib.import_module(
    "75_participant_live_monitoring"
)

loader = importlib.import_module(
    "73_participant_baseline_loading"
)

require = runtime.require
digest = runtime.digest


def read_json(path):

    return json.loads(
        Path(path).read_text(encoding="utf-8-sig")
    )


def verify_protected(protected):

    require(
        all(
            path.is_file()
            and digest(path) == expected
            for path, expected in protected.items()
        ),
        "Protected file integrity failure."
    )


# ==================================================
# 1. LOAD VERIFIED EXPERIMENTAL BASELINE
# ==================================================

def load_candidate():

    baseline = read_json(BASELINE_FILE)

    generation = read_json(GENERATION_REPORT)

    verification = read_json(VERIFICATION_REPORT)

    profile = read_json(PROFILE_FILE)

    require(
        baseline["participant_id"]
        == verification["participant_id"]
        == generation["participant_id"]
        == profile["participant_id"]
        == PID,
        "Participant identity mismatch."
    )

    require(
        baseline["baseline_version"]
        == verification["baseline_version"]
        == generation["baseline_version"]
        == "3.0",
        "Candidate baseline version mismatch."
    )

    require(
        digest(BASELINE_FILE)
        == verification["baseline_sha256"]
        == generation["baseline_sha256"],
        "Candidate baseline hash mismatch."
    )

    require(
        digest(GENERATION_REPORT)
        == verification["generation_report_sha256"],
        "Generation report hash mismatch."
    )

    require(
        verification["independent_loading_verified"]
        is True,
        "Independent baseline verification missing."
    )

    expected_checks = {

        "feature_checks_passed": 24,

        "observation_checks_passed": 21,

        "event_checks_passed": 21,

        "statistical_checks_passed": 40,

        "aggregate_checks_passed": 8
    }

    for name, expected in expected_checks.items():

        require(
            verification[name] == expected,
            f"Incomplete verification: {name}"
        )

    require(
        verification["deviation_engine_compatible"]
        is True
        and verification["protected_files_unchanged"]
        is True,
        "Independent verification incomplete."
    )

    require(
        baseline["baseline_activated"] is False
        and verification["baseline_activated"] is False,
        "Candidate must remain experimentally inactive."
    )

    require(
        baseline["configuration"]
        == generation["configuration"]
        == verification["configuration"],
        "Configuration mismatch."
    )

    require(
        baseline["session_ids"]
        == verification["session_ids"]
        == profile["session_ids"],
        "Session identity mismatch."
    )

    # Verify all original generation source files.

    source_hashes = {

        ROOT / name: expected

        for name, expected
        in generation["protected_source_files"].items()
    }

    verify_protected(source_hashes)

    print("Candidate provenance verification: PASS")

    # Load and verify the original active V2 baseline.

    original = loader.load_personalized_baseline(
        PID,
        verbose=False,
        require_active=True
    )

    require(
        original["baseline"]["baseline_version"] == "2.0",
        "Original active baseline version mismatch."
    )

    require(
        original["baseline_sha256"]
        == baseline["version_history"]
        ["previous_baseline_sha256"],
        "Original baseline integrity mismatch."
    )

    require(
        original["profile"] == profile,
        "Original profile mismatch."
    )

    config = baseline["configuration"]

    require(
        config["open_threshold"]
        == original["configuration"]["open_threshold"] - 0.04,
        "Unexpected candidate open threshold."
    )

    require(
        config["closed_threshold"]
        == original["configuration"]["closed_threshold"],
        "Closed threshold must remain unchanged."
    )

    require(
        baseline["feature_count"] == 8
        and len(baseline["baseline_statistics"]) == 8
        and baseline["session_duration_seconds"] == 300
        and baseline["minimum_time_coverage_percent"] == 90.0,
        "Unexpected baseline requirements."
    )

    print("Original active baseline V2: VERIFIED")
    print("Experimental baseline V3: VERIFIED")

    # Construct the existing runtime data interface.

    data = dict(original)

    data.update({

        "participant_id": PID,

        "profile": profile,

        "baseline": baseline,

        "statistics":
            baseline["baseline_statistics"],

        "configuration": config,

        "baseline_path": str(BASELINE_FILE.resolve()),

        "baseline_sha256": digest(BASELINE_FILE),

        "baseline_version": "3.0",

        "baseline_activated": False,

        "zero_variance_features":
            baseline["zero_variance_features"],

        "reference_duration_seconds": 300,

        "participant_profile_path":
            str(PROFILE_FILE.resolve())
    })

    return data


# ==================================================
# 2. PROTECT EXISTING PROJECT FILES
# ==================================================

def get_protected_files(data):

    protected = {

        path: digest(path)

        for path in (ROOT / "src").glob("*.py")
    }

    for path in (ROOT / "baseline").rglob("*"):

        if path.is_file():

            protected[path] = digest(path)

    for path in [
        GENERATION_REPORT,
        VERIFICATION_REPORT
    ]:

        protected[path] = digest(path)

    generation = read_json(GENERATION_REPORT)

    for name, expected in (
        generation["protected_source_files"].items()
    ):

        path = ROOT / name

        require(
            digest(path) == expected,
            f"Original source changed: {name}"
        )

        protected[path] = expected

    for path, expected in (
        data.get("protected_files", {}).items()
    ):

        protected[Path(path)] = expected

    protected[BASELINE_FILE] = data["baseline_sha256"]

    verify_protected(protected)

    return protected


# ==================================================
# 3. EXPERIMENTAL RUNTIME CONTEXT
# ==================================================


@contextmanager
def candidate_preflight_adapter():

    import ast
    import inspect
    import textwrap

    original = runtime.v3.run_preflight

    tree = ast.parse(
        textwrap.dedent(inspect.getsource(original))
    )

    expected = ast.dump(
        ast.parse(
            'baseline["baseline"]["baseline_version"] == "2.0"',
            mode="eval"
        ).body,
        include_attributes=False
    )

    matches = [
        node for node in ast.walk(tree)
        if isinstance(node, ast.Compare)
        and ast.dump(
            node,
            include_attributes=False
        ) == expected
    ]

    require(
        len(matches) == 1,
        "Unexpected legacy baseline version check."
    )

    # Adapt only the expected version.
    matches[0].comparators[0] = ast.Constant(
        value="3.0"
    )

    labels = [
        node for node in ast.walk(tree)
        if isinstance(node, ast.Constant)
        and node.value == "Personalized baseline V2 compatibility"
    ]

    require(
        len(labels) == 1,
        "Unexpected legacy compatibility test label."
    )

    labels[0].value = (
        "Personalized baseline V3 compatibility"
    )

    ast.fix_missing_locations(tree)

    namespace = {}

    exec(
        compile(
            tree,
            inspect.getsourcefile(original),
            "exec"
        ),
        runtime.v3.__dict__,
        namespace
    )

    adapted = namespace[original.__name__]

    try:

        runtime.v3.run_preflight = adapted

        print(
            "Experimental baseline version adapter: ACTIVE"
        )

        yield

    finally:

        runtime.v3.run_preflight = original

        require(
            runtime.v3.run_preflight is original,
            "Preflight function restoration failed."
        )

        print(
            "Original preflight function restored: True"
        )


@contextmanager
def experimental_runtime(data):

    # Reuse Program 74's existing runtime context.
    # No existing Python source is rewritten.

    with runtime.runtime(data):

        changes = [

            (runtime.final, "BASELINE_VERSION", "3.0"),

            (runtime.final, "LOGS", LOGS),

            (runtime.final, "RESULTS", RESULTS),

            (runtime.v3, "LOGS", LOGS),

            (runtime.v3, "RESULTS", RESULTS),

            (runtime.monitoring, "LOGS", LOGS),

            (runtime.monitoring, "RESULTS", RESULTS),

            (
                runtime.monitoring,
                "WINDOW_NAME",
                "P002 - Experimental Baseline V3"
            ),

            (runtime.audio, "AUDIO_LOGS", LOGS),

            (runtime.audio, "AUDIO_RESULTS", RESULTS)
        ]

        saved = [

            (module, name, getattr(module, name))

            for module, name, value in changes
        ]

        try:

            for module, name, value in changes:

                setattr(module, name, value)

            with live_module.correct_profile_paths():

                require(
                    runtime.v3.ACTIVE_BASELINE is data,
                    "Candidate runtime connection failed."
                )

                require(
                    runtime.final.BASELINE_VERSION == "3.0",
                    "Runtime baseline version mismatch."
                )

                yield

        finally:

            for module, name, value in reversed(saved):

                setattr(module, name, value)


# ==================================================
# 4. MAIN PROGRAM
# ==================================================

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

    require(
        args.camera >= 0,
        "Invalid camera index."
    )

    print("=" * 70)
    print("P002 - EXPERIMENTAL BASELINE V3 RUNTIME")
    print("=" * 70)

    data = load_candidate()

    protected = get_protected_files(data)

    # Record runtime references for restoration checks.

    tracked = [

        (
            runtime.monitoring,
            [
                "BlinkDetector",
                "DecisionEngine",
                "ObservationWindow",
                "ContinuousClosureMonitor",
                "run_live",
                "LOGS",
                "RESULTS",
                "WINDOW_NAME",
                "load_personalized_baseline"
            ]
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
            runtime.final,
            [
                "BASELINE_VERSION",
                "PARTICIPANT_ID",
                "LOGS",
                "RESULTS"
            ]
        ),

        (
            runtime.v3,
            [
                "ACTIVE_BASELINE",
                "ACTIVE_WINDOW",
                "PARTICIPANT_ID",
                "LOGS",
                "RESULTS"
            ]
        )
    ]

    references = [

        (module, name, getattr(module, name))

        for module, names in tracked

        for name in names
    ]

    RESULTS.mkdir(
        parents=True,
        exist_ok=True
    )

    LOGS.mkdir(
        parents=True,
        exist_ok=True
    )

    report = None

    checks = {}

    adapters = []

    try:

        with experimental_runtime(data), candidate_preflight_adapter():

            checks = runtime.final.verify_live_runtime(
                data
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

            print("\n--- CANDIDATE CONFIGURATION ---")

            print("Participant:", PID)

            print("Baseline version: 3.0")

            print(
                "Open threshold:",
                data["configuration"]["open_threshold"]
            )

            print(
                "Closed threshold:",
                data["configuration"]["closed_threshold"]
            )

            print("Observation window: 300 seconds")

            print("Minimum coverage: 90%")

            print("Decision engine: Recovery-aware V3")

            print("Audio module: Existing verified module")

            print("Profile path adapter: PASS")

            if args.mode == "live":

                print(
                    "\nStationary experimental test only."
                )

                print(
                    "Do not drive or deliberately induce fatigue."
                )

                confirmation = input(
                    "Confirm you are P002, consent to monitoring, "
                    "and are seated safely. Type YES: "
                ).strip().upper()

                if confirmation == "YES":

                    report = runtime.final.run_live(
                        data,
                        args.duration,
                        args.camera,
                        protected
                    )

                else:

                    print("Live test cancelled.")

    finally:

        verify_protected(protected)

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

    # ==============================================
    # 5. SAVE EXPERIMENTAL INTEGRATION REPORT
    # ==============================================

    stamp = datetime.now().strftime(
        "%Y%m%d_%H%M%S_%f"
    )

    integration_report = {

        "participant_id": PID,

        "baseline_version": "3.0",

        "baseline_file": str(BASELINE_FILE),

        "baseline_sha256": digest(BASELINE_FILE),

        "configuration": data["configuration"],

        "verification_report":
            str(VERIFICATION_REPORT),

        "verification_report_sha256":
            digest(VERIFICATION_REPORT),

        "runtime_checks": checks,

        "adapter_checks": adapters,

        "preflight_passed": True,

        "protected_files_verified": len(protected),

        "protected_files_unchanged": True,

        "original_runtime_restored": True,

        "original_active_baseline_preserved": True,

        "profile_modified": False,

        "baseline_activated": False,

        "experimental_runtime_selected": True,

        "live_session_completed":
            bool(
                report
                and report["live_execution_completed"]
            ),

        "live_session_id":
            report["session_id"] if report else None,

        "scenario_validation_passed": None,

        "physical_audio_verified": False,

        "clinical_validation": False,

        "driving_validation": False,

        "detection_accuracy_established": False
    }

    report_path = (
        RESULTS
        / f"experimental_runtime_integration_{stamp}.json"
    )

    with report_path.open(
        "x", encoding="utf-8"
    ) as file:

        json.dump(
            integration_report,
            file,
            indent=2,
            allow_nan=False
        )

    print("\n" + "=" * 70)
    print("EXPERIMENTAL RUNTIME SUMMARY")
    print("=" * 70)

    print("Participant:", PID)

    print("Baseline version: 3.0")

    print(
        "Runtime checks:",
        f"{sum(checks.values())}/{len(checks)}"
    )

    print(
        "Adapter checks:",
        f"{sum(c['passed'] for c in adapters)}/{len(adapters)}"
    )

    print("Protected files verified:", len(protected))

    print("Protected files unchanged: True")

    print("Original runtime restored: True")

    print("Original V2 baseline preserved: True")

    print("Participant profile modified: False")

    print("New baseline activated: False")

    print(
        "Live session completed:",
        integration_report["live_session_completed"]
    )

    if args.mode == "check":

        print("Webcam opened: False")

        print("Physical audio played: False")

    print("\nIntegration report:", report_path)

    print("\nEXPERIMENTAL RUNTIME PREFLIGHT PASSED")


if __name__ == "__main__":

    main()
