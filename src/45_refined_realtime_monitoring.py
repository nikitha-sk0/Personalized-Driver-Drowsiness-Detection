
import importlib
import hashlib

from pathlib import Path


# ==========================================================
# 1. PROJECT CONFIGURATION
# ==========================================================

PROJECT = Path(__file__).resolve().parents[1]

SRC = PROJECT / "src"

ENGINE_VERSION = "2.0"

PARTICIPANT_ID = "P001"

REFINED_LOGS = (
    PROJECT / "logs" / "Refined_V2"
)

REFINED_RESULTS = (
    PROJECT / "results" / "Refined_V2"
)

ORIGINAL_MONITORING_FILE = (
    SRC / "43_realtime_personalized_monitoring.py"
)

ORIGINAL_ENGINE_FILE = (
    SRC / "42_decision_engine.py"
)

REFINED_ENGINE_FILE = (
    SRC / "44_refined_decision_engine.py"
)


# ==========================================================
# 2. IMPORT EXISTING PROGRAMS
# ==========================================================

monitoring = importlib.import_module(
    "43_realtime_personalized_monitoring"
)

refined = importlib.import_module(
    "44_refined_decision_engine"
)

original = importlib.import_module(
    "42_decision_engine"
)


# ==========================================================
# 3. FILE INTEGRITY HELPER
# ==========================================================

def file_hash(path):

    digest = hashlib.sha256()

    with open(path, "rb") as file:

        for block in iter(
            lambda: file.read(65536), b""
        ):

            digest.update(block)

    return digest.hexdigest()


def require(condition, message):

    if not condition:

        raise RuntimeError(message)


# ==========================================================
# 4. PRESERVE ORIGINAL FUNCTIONS
# ==========================================================

original_preflight = monitoring.preflight

original_dashboard = monitoring.build_dashboard


# ==========================================================
# 5. REFINED DASHBOARD
# ==========================================================

def refined_dashboard(
    frame,
    elapsed,
    fps,
    average_ear,
    detector_state,
    face_count,
    decision,
    window_result,
    comparison,
    baseline
):

    # Reuse the complete original dashboard.

    dashboard = original_dashboard(

        frame,

        elapsed,

        fps,

        average_ear,

        detector_state,

        face_count,

        decision,

        window_result,

        comparison,

        baseline
    )

    # Display the active engine version.

    monitoring.put_text(

        dashboard,

        "Engine V2.0",

        (470, 25),

        color=(0, 255, 255),

        scale=0.5,

        thickness=1
    )

    return dashboard


# ==========================================================
# 6. REFINED PREFLIGHT
# ==========================================================

def refined_preflight():

    print("=" * 65)

    print("REFINED REAL-TIME MONITORING")

    print("=" * 65)

    print("Participant:", PARTICIPANT_ID)

    print("Decision engine version:", ENGINE_VERSION)

    print("Monitoring pipeline: Program 43")

    print("Active decision engine: Program 44")

    print("Audible alert enabled: No")

    print()

    # Verify that Program 43 is using the refined engine.

    require(

        monitoring.DecisionEngine
        is refined.DecisionEngine,

        "Refined decision engine is not active."
    )

    require(

        monitoring.DecisionEngine
        is not original.DecisionEngine,

        "Original decision engine is still active."
    )

    require(

        issubclass(
            refined.DecisionEngine,
            original.DecisionEngine
        ),

        "Refined engine inheritance check failed."
    )

    require(

        monitoring.ContinuousClosureMonitor
        is refined.ContinuousClosureMonitor,

        "Continuous closure monitor is not active."
    )

    require(

        monitoring.UPDATE_INTERVAL
        == refined.UPDATE_INTERVAL,

        "Statistical update interval mismatch."
    )

    print("[PASS] Refined decision engine connected.")

    print("[PASS] Original engine replaced in memory.")

    print("[PASS] Inheritance compatibility verified.")

    print("[PASS] Continuous closure monitor retained.")

    print("[PASS] Statistical update interval verified.")

    # Run the original preflight using the new engine.

    baseline = original_preflight()

    # Test the actual engine connected to monitoring.

    print("\n--- INTEGRATED ENGINE SMOKE TEST ---")

    normal_features = {

        name: values["mean"]

        for name, values
        in baseline["statistics"].items()
    }

    duration = baseline[
        "reference_duration_seconds"
    ]

    normal_comparison = monitoring.compare_parameters(

        current_features=normal_features,

        baseline=baseline,

        observation_duration_seconds=duration,

        valid_observation_seconds=duration,

        known_state_seconds=duration
    )

    normal_engine = monitoring.DecisionEngine()

    normal_result = normal_engine.update_statistics(

        normal_comparison,

        duration
    )

    require(

        normal_result["status"] == "NORMAL",

        "Integrated normal-behaviour test failed."
    )

    print("[PASS] Integrated normal-behaviour test.")

    # Reproduce the previously observed deviation pattern.

    correlated_features = normal_features.copy()

    correlated_features["blink_rate"] = 21.40

    correlated_features["perclos"] = 3.6825

    correlated_comparison = (
        monitoring.compare_parameters(

            current_features=correlated_features,

            baseline=baseline,

            observation_duration_seconds=duration,

            valid_observation_seconds=duration,

            known_state_seconds=duration
        )
    )

    correlated_engine = monitoring.DecisionEngine()

    for index in range(3):

        timestamp = (
            duration
            + index * monitoring.UPDATE_INTERVAL
        )

        result = correlated_engine.update_statistics(

            correlated_comparison,

            timestamp
        )

        require(

            result["status"] == "WARNING",

            "Correlated evidence generated an alert."
        )

        require(

            result["consecutive_high_updates"] == 0,

            "Nonqualifying evidence increased persistence."
        )

    print("[PASS] Integrated correlated-evidence protection.")

    # Verify that immediate closure alerts remain available.

    closure_engine = monitoring.DecisionEngine()

    configuration = baseline["configuration"]

    closure_monitor = monitoring.ContinuousClosureMonitor(

        closed_threshold=configuration[
            "closed_threshold"
        ],

        max_frame_gap=configuration[
            "max_frame_gap_seconds"
        ]
    )

    low_ear = (
        configuration["closed_threshold"] * 0.5
    )

    for index in range(23):

        timestamp = index / 10.0

        closure_result = closure_monitor.update(

            timestamp=timestamp,

            ear=low_ear,

            valid_measurement=True
        )

    final_result = closure_engine.final_decision(

        closure_result,

        timestamp
    )

    require(

        final_result["final_status"] == "ALERT",

        "Immediate closure alert failed."
    )

    require(

        final_result["reason"]
        == "SUSTAINED_EYE_CLOSURE",

        "Incorrect immediate alert reason."
    )

    print("[PASS] Integrated immediate closure alert.")

    print("\n--- REFINED MONITORING CONFIGURATION ---")

    print("Engine version:", ENGINE_VERSION)

    print("Observation duration:", duration)

    print("Update interval:", monitoring.UPDATE_INTERVAL)

    print(

        "Required persistent updates:",

        refined.REQUIRED_PERSISTENT_UPDATES
    )

    print("Corroborating closure evidence required: Yes")

    print("Independent closure monitoring: Enabled")

    print("Log directory:", monitoring.LOGS)

    print("Results directory:", monitoring.RESULTS)

    print("Webcam opened during preflight: No")

    print("Audible alert enabled: No")

    print("\nALL REFINED INTEGRATION CHECKS PASSED")

    return baseline


# ==========================================================
# 7. CONNECT REFINED ENGINE TO MONITORING
# ==========================================================

def configure_monitoring():

    require(

        refined.ENGINE_VERSION == ENGINE_VERSION,

        "Unexpected refined engine version."
    )

    # Replace the active decision engine in memory.
    # Original Python source files remain unchanged.

    monitoring.DecisionEngine = (
        refined.DecisionEngine
    )

    monitoring.ContinuousClosureMonitor = (
        refined.ContinuousClosureMonitor
    )

    monitoring.decision_module = refined

    monitoring.UPDATE_INTERVAL = (
        refined.UPDATE_INTERVAL
    )

    # Separate refined-session output files.

    monitoring.LOGS = REFINED_LOGS

    monitoring.RESULTS = REFINED_RESULTS

    monitoring.WINDOW_NAME = (
        "Personalized Drowsiness Monitoring - V2.0"
    )

    # Connect the updated preflight and dashboard.

    monitoring.preflight = refined_preflight

    monitoring.build_dashboard = refined_dashboard


# ==========================================================
# 8. MAIN PROGRAM
# ==========================================================

def main():

    protected_files = [

        ORIGINAL_ENGINE_FILE,

        ORIGINAL_MONITORING_FILE,

        REFINED_ENGINE_FILE
    ]

    for path in protected_files:

        require(

            path.is_file(),

            f"Required file missing: {path}"
        )

    hashes_before = {

        path: file_hash(path)

        for path in protected_files
    }

    # Preserve original runtime references.

    original_settings = {

        "DecisionEngine": monitoring.DecisionEngine,

        "ContinuousClosureMonitor":
            monitoring.ContinuousClosureMonitor,

        "decision_module": monitoring.decision_module,

        "UPDATE_INTERVAL": monitoring.UPDATE_INTERVAL,

        "LOGS": monitoring.LOGS,

        "RESULTS": monitoring.RESULTS,

        "WINDOW_NAME": monitoring.WINDOW_NAME,

        "preflight": monitoring.preflight,

        "build_dashboard": monitoring.build_dashboard
    }

    try:

        configure_monitoring()

        # Reuse Program 43's complete command-line interface,
        # consent verification and live webcam pipeline.

        monitoring.main()

    finally:

        # Restore the original runtime references.

        for name, value in original_settings.items():

            setattr(monitoring, name, value)

        print("\n" + "=" * 65)

        print("SOURCE FILE INTEGRITY VERIFICATION")

        print("=" * 65)

        all_unchanged = True

        for path in protected_files:

            unchanged = (

                path.is_file()

                and file_hash(path)
                == hashes_before[path]
            )

            all_unchanged = (
                all_unchanged and unchanged
            )

            print(f"{path.name}: {unchanged}")

        print("\nAll source files unchanged:", all_unchanged)

        require(

            all_unchanged,

            "Source file integrity verification failed."
        )


if __name__ == "__main__":

    main()

#python -m py_compile src/45_refined_realtime_monitoring.py
#python src/45_refined_realtime_monitoring.py