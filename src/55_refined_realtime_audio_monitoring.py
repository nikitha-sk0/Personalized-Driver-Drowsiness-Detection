import argparse
import importlib
import hashlib
import json
import math

from pathlib import Path
from datetime import datetime
from contextlib import contextmanager


# ==========================================================
# 1. PROJECT CONFIGURATION
# ==========================================================

PROJECT = Path(__file__).resolve().parents[1]

SRC = PROJECT / "src"

PARTICIPANT_ID = "P001"

SYSTEM_VERSION = "2.0"

LOGS = PROJECT / "logs" / "Final_V2"

RESULTS = PROJECT / "results" / "Final_V2"

PROFILE_DIR = (
    PROJECT / "baseline" / "profiles" / PARTICIPANT_ID
)

PROFILE_FILE = PROFILE_DIR / "profile.json"

V1_FILE = PROFILE_DIR / "personalized_baseline.json"

V2_FILE = PROFILE_DIR / "personalized_baseline_v2.json"

VERIFICATION_REPORT = (
    PROJECT / "results"
    / "refined_baseline_loading_P001_20261210_155208_867858.json"
)


# ==========================================================
# 2. IMPORT EXISTING MODULES
# ==========================================================

monitoring = importlib.import_module(
    "43_realtime_personalized_monitoring"
)

refined_monitoring = importlib.import_module(
    "45_refined_realtime_monitoring"
)

audio_integration = importlib.import_module(
    "49_realtime_audio_integration"
)

refined_detector = importlib.import_module(
    "50_refined_blink_detector"
)

refined_loader = importlib.import_module(
    "54_refined_baseline_loading"
)

decision_module = importlib.import_module(
    "44_refined_decision_engine"
)

audio_module = importlib.import_module(
    "47_audio_alert_module"
)


# ==========================================================
# 3. HELPER FUNCTIONS
# ==========================================================

def require(condition, message):

    if not condition:
        raise RuntimeError(message)


def file_hash(path):

    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest()


def load_json(path):

    return json.loads(
        path.read_text(encoding="utf-8-sig")
    )


def save_json(path, data):

    path.write_text(
        json.dumps(
            data,
            indent=4,
            allow_nan=False
        ),
        encoding="utf-8"
    )


def get_protected_files():

    files = [
        PROFILE_FILE,
        V1_FILE,
        V2_FILE,
        VERIFICATION_REPORT
    ]

    for number in range(33, 55):

        matches = list(
            SRC.glob(f"{number}_*.py")
        )

        # Exclude backup copies.

        files.extend(
            path for path in matches
            if "backup" not in path.name.lower()
        )

    baseline = load_json(V2_FILE)

    files.append(
        PROJECT / baseline["quality_report"]
    )

    profile = load_json(PROFILE_FILE)

    files.append(
        PROJECT / profile["calibration_file"]
    )

    return list(dict.fromkeys(files))


# ==========================================================
# 4. CONTROLLED RUNTIME CONFIGURATION
# ==========================================================

@contextmanager
def configure_final_runtime():

    monitoring_names = [
        "BlinkDetector",
        "load_personalized_baseline",
        "DecisionEngine",
        "ContinuousClosureMonitor",
        "decision_module",
        "UPDATE_INTERVAL",
        "LOGS",
        "RESULTS",
        "WINDOW_NAME",
        "preflight",
        "build_dashboard"
    ]

    audio_names = [
        "AUDIO_LOGS",
        "AUDIO_RESULTS",
        "INTEGRATION_VERSION"
    ]

    original_monitoring = {
        name: getattr(monitoring, name)
        for name in monitoring_names
    }

    original_audio = {
        name: getattr(audio_integration, name)
        for name in audio_names
    }

    try:

        # Install the previously tested
        # refined decision engine.

        refined_monitoring.configure_monitoring()

        # Replace the original blink detector.

        monitoring.BlinkDetector = (
            refined_detector.BlinkDetector
        )

        # Replace the original baseline loader.

        monitoring.load_personalized_baseline = (
            refined_loader.load_personalized_baseline
        )

        # Keep final-system recordings separate.

        monitoring.LOGS = LOGS

        monitoring.RESULTS = RESULTS

        monitoring.WINDOW_NAME = (
            "Personalized Drowsiness Monitoring"
            " - Final V2.0"
        )

        audio_integration.AUDIO_LOGS = LOGS

        audio_integration.AUDIO_RESULTS = RESULTS

        audio_integration.INTEGRATION_VERSION = (
            SYSTEM_VERSION
        )

        yield

    finally:

        # Restore the original module references.

        for name, value in original_monitoring.items():

            setattr(
                monitoring,
                name,
                value
            )

        for name, value in original_audio.items():

            setattr(
                audio_integration,
                name,
                value
            )


# ==========================================================
# 5. VERIFY RUNTIME COMPONENTS
# ==========================================================

def verify_runtime(baseline):

    config = baseline["configuration"]

    checks = {

        "refined_detector_connected":
            monitoring.BlinkDetector
            is refined_detector.BlinkDetector,

        "refined_loader_connected":
            monitoring.load_personalized_baseline
            is refined_loader.load_personalized_baseline,

        "detector_version_verified":
            refined_detector.DETECTOR_VERSION == "2.0",

        "baseline_version_verified":
            baseline["baseline"]["baseline_version"]
            == "2.0",

        "detector_baseline_compatible":
            config["detector_version"]
            == "50_refined_blink_detector",

        "correct_baseline_file":
            Path(baseline["baseline_path"]).resolve()
            == V2_FILE.resolve(),

        "participant_verified":
            baseline["participant_id"] == PARTICIPANT_ID,

        "decision_engine_connected":
            monitoring.DecisionEngine
            is decision_module.DecisionEngine,

        "audio_decision_engine_compatible":
            issubclass(
                audio_integration.AudioEnabledDecisionEngine,
                decision_module.DecisionEngine
            ),

        "closure_monitor_connected":
            monitoring.ContinuousClosureMonitor
            is decision_module.ContinuousClosureMonitor,

        "observation_window_verified":
            baseline["reference_duration_seconds"] == 300,

        "update_interval_verified":
            monitoring.UPDATE_INTERVAL == 5.0,

        "threshold_order_verified":
            0 < config["closed_threshold"]
            < config["open_threshold"],

        "audio_module_version_verified":
            audio_module.AUDIO_MODULE_VERSION == "1.0",

        "log_directory_verified":
            monitoring.LOGS
            == audio_integration.AUDIO_LOGS
            == LOGS,

        "results_directory_verified":
            monitoring.RESULTS
            == audio_integration.AUDIO_RESULTS
            == RESULTS
    }

    print("\n--- FINAL RUNTIME COMPONENT CHECKS ---")

    for name, passed in checks.items():

        print(
            f"[{'PASS' if passed else 'FAIL'}] {name}"
        )

    require(
        all(checks.values()),
        "Final runtime component verification failed."
    )

    return checks


# ==========================================================
# 6. VERIFY BASELINE PROVENANCE
# ==========================================================

def verify_baseline_provenance(baseline):

    report = load_json(VERIFICATION_REPORT)

    require(
        report["baseline_loading_successful"] is True,
        "Baseline V2 loading was not verified."
    )

    require(
        report["ready_for_refined_runtime_integration"]
        is True,
        "Baseline V2 is not ready for integration."
    )

    require(
        report["participant_id"] == PARTICIPANT_ID,
        "Verification report participant mismatch."
    )

    require(
        report["baseline_sha256"]
        == baseline["baseline_sha256"]
        == file_hash(V2_FILE),
        "Baseline V2 integrity mismatch."
    )

    require(
        report["detector_sha256"]
        == file_hash(
            SRC / "50_refined_blink_detector.py"
        ),
        "Refined detector source mismatch."
    )

    require(
        report["configuration"]
        == baseline["configuration"],
        "Verified configuration mismatch."
    )

    print("[PASS] Baseline V2 verification report.")
    print("[PASS] Baseline V2 SHA-256 integrity.")
    print("[PASS] Refined detector SHA-256 integrity.")


# ==========================================================
# 7. SYNTHETIC REFINED DETECTOR TEST
# ==========================================================

def test_refined_detector(baseline):

    config = baseline["configuration"]

    detector = monitoring.BlinkDetector(
        open_threshold=config["open_threshold"],
        closed_threshold=config["closed_threshold"],
        max_frame_gap=config["max_frame_gap_seconds"],
        max_transition_time=config[
            "max_transition_seconds"
        ]
    )

    open_threshold = config["open_threshold"]

    closed_threshold = config["closed_threshold"]

    open_ear = open_threshold + 0.05

    closed_ear = closed_threshold * 0.5

    intermediate_ear = (
        open_threshold + closed_threshold
    ) / 2

    timestamp = 0.0

    events = []

    def feed(ear):

        nonlocal timestamp

        event = detector.update(
            ear,
            timestamp
        )

        timestamp += 0.04

        if event is not None:
            events.append(event)

    # Establish the OPEN state.

    for _ in range(5):
        feed(open_ear)

    # Begin eye closure.

    feed(intermediate_ear)

    feed(closed_ear)

    # Simulate an unsuccessful reopening.

    feed(intermediate_ear)

    feed(closed_ear)

    # Maintain a prolonged closure.

    for _ in range(75):
        feed(closed_ear)

    # Complete reopening.

    feed(intermediate_ear)

    feed(open_ear)

    require(
        len(events) == 1,
        "Refined detector did not recover the closure."
    )

    require(
        detector.recovered_reopenings == 1,
        "Unsuccessful reopening was not recovered."
    )

    require(
        events[0]["closed_eye_time"] >= 1.0,
        "Recovered event is not a prolonged closure."
    )

    require(
        detector.state == "OPEN",
        "Detector did not recover to OPEN."
    )

    print("\n--- REFINED DETECTOR SMOKE TEST ---")

    print("[PASS] Unsuccessful reopening recovered.")

    print("[PASS] Prolonged closure recorded.")

    print("[PASS] Detector returned to OPEN.")

    print(
        "Recovered closed-eye duration:",
        events[0]["closed_eye_time"]
    )

    return {
        "passed": True,
        "recovered_reopenings":
            detector.recovered_reopenings,
        "event": events[0]
    }
# ==========================================================
# 8. VERIFY DEVIATION ENGINE WITH BASELINE V2
# ==========================================================

def test_baseline_comparison(baseline):

    reference_features = {
        name: data["mean"]
        for name, data in baseline["statistics"].items()
    }

    duration = baseline[
        "reference_duration_seconds"
    ]

    comparison = monitoring.compare_parameters(
        reference_features,
        baseline,
        duration,
        duration,
        duration
    )

    require(
        comparison["comparison_status"]
        == "COMPARISON_COMPLETED",
        "Baseline V2 comparison failed."
    )

    feature_results = comparison["feature_results"]

    require(
        isinstance(feature_results, dict),
        "Unexpected feature results structure."
    )

    require(
        set(feature_results) == set(reference_features),
        "Not all eight parameters were compared."
    )

    print("\n--- BASELINE V2 COMPARISON TEST ---")

    for name, result in feature_results.items():

        require(
            math.isclose(
                result["difference"],
                0.0,
                rel_tol=0.0,
                abs_tol=1e-8
            ),
            f"{name}: Reference comparison is not zero."
        )

        print(
            f"[PASS] {name}: "
            f"Difference = {result['difference']:.8f}"
        )

    print(
        "[PASS] Deviation engine accepts baseline V2."
    )

    print(
        "[PASS] Reference-to-reference differences are zero."
    )

    return comparison




# ==========================================================
# 9. FINAL SYSTEM PREFLIGHT
# ==========================================================

def preflight():

    print("=" * 65)

    print("FINAL REFINED SYSTEM PREFLIGHT")

    print("=" * 65)

    print("System version:", SYSTEM_VERSION)

    print("Participant:", PARTICIPANT_ID)

    # Reuse Program 49 preflight.
    # Program 43 now resolves the V2 detector
    # and V2 baseline loader.

    baseline = audio_integration.preflight()

    verify_baseline_provenance(baseline)

    runtime_checks = verify_runtime(baseline)

    detector_test = test_refined_detector(baseline)

    test_baseline_comparison(baseline)

    RESULTS.mkdir(
        parents=True,
        exist_ok=True
    )

    timestamp = datetime.now().strftime(
        "%Y%m%d_%H%M%S_%f"
    )

    report_path = (
        RESULTS
        / f"final_system_preflight_{timestamp}.json"
    )

    report = {
        "participant_id": PARTICIPANT_ID,
        "system_version": SYSTEM_VERSION,
        "baseline_version": "2.0",
        "detector_version": "2.0",
        "decision_engine_version": "2.0",
        "audio_module_version": "1.0",
        "baseline_sha256": baseline["baseline_sha256"],
        "configuration": baseline["configuration"],
        "runtime_checks": runtime_checks,
        "refined_detector_test": detector_test,
        "baseline_comparison_passed": True,
        "preflight_passed": True,
        "webcam_opened": False,
        "physical_audio_played": False,
        "clinical_validation": False,
        "driving_validation": False
    }

    save_json(
        report_path,
        report
    )

    print("\n" + "=" * 65)

    print("FINAL PREFLIGHT SUMMARY")

    print("=" * 65)

    print(
        "Runtime component checks:",
        sum(runtime_checks.values()),
        "/",
        len(runtime_checks)
    )

    print("Refined detector smoke test: PASS")

    print("Baseline V2 comparison: PASS")

    print("Audio integration smoke test: PASS")

    print("Webcam opened: No")

    print("Physical audio played: No")

    print("Preflight report:", report_path)

    print("\nALL FINAL SYSTEM PREFLIGHT CHECKS PASSED")

    return baseline


# ==========================================================
# 10. SAVE FINAL SESSION VERSION INFORMATION
# ==========================================================

def annotate_session_reports(
    baseline,
    previous_summaries
):

    new_summaries = sorted(
        set(
            RESULTS.glob(
                "live_monitoring_summary_*.json"
            )
        ) - previous_summaries
    )

    require(
        len(new_summaries) == 1,
        "Could not identify one new monitoring summary."
    )

    summary_path = new_summaries[0]

    summary = load_json(summary_path)

    session_id = summary["session_id"]

    audio_path = (
        RESULTS
        / f"audio_integration_summary_{session_id}.json"
    )

    require(
        audio_path.is_file(),
        "Final audio report missing."
    )

    version_information = {
        "system_version": SYSTEM_VERSION,
        "blink_detector_version": "2.0",
        "blink_detector_module":
            "50_refined_blink_detector",
        "baseline_version": "2.0",
        "baseline_loader_version": "2.0",
        "baseline_file": str(V2_FILE),
        "baseline_sha256": baseline["baseline_sha256"],
        "decision_engine_version": "2.0",
        "configuration": baseline["configuration"],
        "runtime_baseline_selected": True,
        "participant_profile_updated": False,
        "clinical_validation": False,
        "driving_validation": False
    }

    for path in [summary_path, audio_path]:

        data = load_json(path)

        data.update(version_information)

        save_json(path, data)

    print("\n--- FINAL SESSION VERSION VERIFICATION ---")

    print("Session:", session_id)

    print("Blink detector: V2.0")

    print("Personalized baseline: V2.0")

    print("Decision engine: V2.0")

    print("Audio module: V1.0")

    print("Monitoring summary:", summary_path)

    print("Audio summary:", audio_path)


# ==========================================================
# 11. LIVE MONITORING
# ==========================================================

def run_live(baseline, duration, camera_index):

    LOGS.mkdir(
        parents=True,
        exist_ok=True
    )

    RESULTS.mkdir(
        parents=True,
        exist_ok=True
    )

    previous_summaries = set(
        RESULTS.glob(
            "live_monitoring_summary_*.json"
        )
    )

    verify_runtime(baseline)

    print("\n" + "=" * 65)

    print("FINAL REFINED LIVE MONITORING")

    print("=" * 65)

    print("System version:", SYSTEM_VERSION)

    print("Blink detector: V2.0")

    print("Personalized baseline: V2.0")

    print("Audible alerts: Enabled")

    print("Duration:", duration, "seconds")

    # Reuse the existing audio-enabled
    # real-time monitoring implementation.

    audio_integration.run_audio_live(
        baseline,
        duration,
        camera_index
    )

    annotate_session_reports(
        baseline,
        previous_summaries
    )


# ==========================================================
# 12. MAIN PROGRAM
# ==========================================================

def main():

    parser = argparse.ArgumentParser()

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

    protected_files = get_protected_files()

    before_hashes = {
        path: file_hash(path)
        for path in protected_files
    }

    try:

        with configure_final_runtime():

            baseline = preflight()

            if args.mode == "preflight":

                print(
                    "\nPreflight completed successfully."
                )

                print(
                    "Live monitoring not started."
                )

                return

            print("\nEXPERIMENTAL MONITORING ONLY")

            print("Do not use while driving.")

            confirmation = input(
                "Is participant P001 present and "
                "consenting? Type YES: "
            ).strip().upper()

            if confirmation != "YES":

                print("Monitoring cancelled.")

                return

            run_live(
                baseline,
                args.duration,
                args.camera
            )

    finally:

        print("\n" + "=" * 65)

        print("PROTECTED FILE INTEGRITY")

        print("=" * 65)

        integrity = {
            path.name: (
                path.is_file()
                and file_hash(path) == before_hashes[path]
            )
            for path in protected_files
        }

        for name, unchanged in integrity.items():

            print(f"{name}: {unchanged}")

        require(
            all(integrity.values()),
            "Protected file integrity verification failed."
        )

        print("\nOriginal baseline preserved: True")

        print("Refined baseline preserved: True")

        print("Participant profile preserved: True")

        print("All protected files unchanged: True")

        print("Original runtime references restored.")


if __name__ == "__main__":

    main()

#python -m py_compile src/55_refined_realtime_audio_monitoring.py
#python src/55_refined_realtime_audio_monitoring.py --mode preflight
#python src/55_refined_realtime_audio_monitoring.py --mode live --duration 360