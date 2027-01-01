import argparse
import importlib
import hashlib
import json
import time
import threading

from pathlib import Path
from datetime import datetime


# ============================================================
# 1. PROJECT CONFIGURATION
# ============================================================

PROJECT = Path(__file__).resolve().parents[1]
SRC = PROJECT / "src"

PARTICIPANT_ID = "P001"

INTEGRATION_VERSION = "1.0"

AUDIO_LOGS = PROJECT / "logs" / "Audio_V1"

AUDIO_RESULTS = PROJECT / "results" / "Audio_V1"

PROTECTED_FILES = [
    SRC / "42_decision_engine.py",
    SRC / "43_realtime_personalized_monitoring.py",
    SRC / "44_refined_decision_engine.py",
    SRC / "45_refined_realtime_monitoring.py",
    SRC / "46_audio_compatibility.py",
    SRC / "47_audio_alert_module.py",
    SRC / "48_audio_module_testing.py"
]


# ============================================================
# 2. IMPORT EXISTING MODULES
# ============================================================

monitoring = importlib.import_module(
    "43_realtime_personalized_monitoring"
)

refined = importlib.import_module(
    "44_refined_decision_engine"
)

refined_monitoring = importlib.import_module(
    "45_refined_realtime_monitoring"
)

audio_module = importlib.import_module(
    "47_audio_alert_module"
)

AudioAlertController = (
    audio_module.AudioAlertController
)

BaseDecisionEngine = refined.DecisionEngine

ACTIVE_AUDIO_CONTROLLER = None


# ============================================================
# 3. UTILITY FUNCTIONS
# ============================================================

def require(condition, message):

    if not condition:

        raise RuntimeError(message)


def file_hash(path):

    digest = hashlib.sha256()

    with open(path, "rb") as file:

        for block in iter(
            lambda: file.read(65536),
            b""
        ):

            digest.update(block)

    return digest.hexdigest()


def save_json(path, data):

    path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    temporary_path = path.with_suffix(".tmp")

    with temporary_path.open(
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


def wait_until(predicate, timeout=3.0):

    deadline = time.monotonic() + timeout

    while time.monotonic() < deadline:

        if predicate():

            return True

        time.sleep(0.005)

    return predicate()


# ============================================================
# 4. AUDIO-ENABLED DECISION ENGINE
# ============================================================

class AudioEnabledDecisionEngine(
    BaseDecisionEngine
):

    def final_decision(
        self,
        closure_result,
        current_timestamp
    ):

        # Preserve the original refined decision logic.

        decision = super().final_decision(
            closure_result,
            current_timestamp
        )

        controller = ACTIVE_AUDIO_CONTROLLER

        # Connect the final decision to the audio worker.

        if controller is not None:

            controller.update(
                decision["final_status"]
            )

        # Audio playback is asynchronous.
        # Do not claim that sound has already played.

        return decision


# ============================================================
# 5. AUDIO-ENABLED DASHBOARD
# ============================================================

def audio_dashboard(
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

    dashboard = (
        refined_monitoring.refined_dashboard(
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
    )

    controller = ACTIVE_AUDIO_CONTROLLER

    if controller is None:

        audio_text = "Audio: OFF"
        audio_color = (180, 180, 180)

    else:

        statistics = controller.get_statistics()

        if statistics["failed_beeps"] > 0:

            audio_text = "Audio: ERROR"
            audio_color = (0, 0, 255)

        elif statistics["currently_playing"]:

            audio_text = "Audio: PLAYING"
            audio_color = (0, 0, 255)

        elif decision["final_status"] == "ALERT":

            audio_text = "Audio: ALERT ACTIVE"
            audio_color = (0, 165, 255)

        else:

            audio_text = "Audio: READY"
            audio_color = (0, 255, 0)

    monitoring.put_text(
        dashboard,
        audio_text,
        (15, 455),
        color=audio_color,
        scale=0.5,
        thickness=1
    )

    return dashboard


# ============================================================
# 6. SIMULATED INTEGRATION TEST
# ============================================================

def test_audio_integration(baseline):

    global ACTIVE_AUDIO_CONTROLLER

    sound_started = threading.Event()

    simulated_calls = []

    def simulated_sound(
        frequency,
        duration_ms
    ):

        simulated_calls.append({
            "frequency": frequency,
            "duration_ms": duration_ms
        })

        sound_started.set()

        time.sleep(duration_ms / 1000)

    controller = AudioAlertController(
        frequency=1000,
        duration_ms=50,
        repeat_interval=0.3,
        sound_function=simulated_sound
    )

    ACTIVE_AUDIO_CONTROLLER = controller

    try:

        controller.start()

        engine = AudioEnabledDecisionEngine()

        configuration = baseline[
            "configuration"
        ]

        closed_threshold = configuration[
            "closed_threshold"
        ]

        closure_monitor = (
            refined.ContinuousClosureMonitor(
                closed_threshold=closed_threshold,
                max_frame_gap=configuration[
                    "max_frame_gap_seconds"
                ]
            )
        )

        open_ear = (
            configuration["open_threshold"]
            + 0.05
        )

        closed_ear = closed_threshold * 0.5

        # ----------------------------------------------------
        # TEST 1 - OPEN EYES
        # ----------------------------------------------------

        closure_result = closure_monitor.update(
            timestamp=0.0,
            ear=open_ear,
            valid_measurement=True
        )

        decision = engine.final_decision(
            closure_result,
            0.0
        )

        require(
            decision["final_status"] == "WARMING_UP",
            "Unexpected initial decision."
        )

        require(
            controller.get_statistics()[
                "beep_attempts"
            ] == 0,
            "Initial status generated audio."
        )

        print(
            "[PASS] Initial monitoring remains silent."
        )

        # ----------------------------------------------------
        # TEST 2 - CLOSURE WARNING
        # ----------------------------------------------------

        for index in range(1, 13):

            timestamp = index / 10.0

            closure_result = (
                closure_monitor.update(
                    timestamp=timestamp,
                    ear=closed_ear,
                    valid_measurement=True
                )
            )

            decision = engine.final_decision(
                closure_result,
                timestamp
            )

        require(
            decision["final_status"] == "WARNING",
            "Expected closure WARNING."
        )

        require(
            controller.get_statistics()[
                "beep_attempts"
            ] == 0,
            "WARNING incorrectly generated audio."
        )

        print(
            "[PASS] Closure WARNING remains silent."
        )

        # ----------------------------------------------------
        # TEST 3 - SUSTAINED CLOSURE ALERT
        # ----------------------------------------------------

        for index in range(13, 24):

            timestamp = index / 10.0

            closure_result = (
                closure_monitor.update(
                    timestamp=timestamp,
                    ear=closed_ear,
                    valid_measurement=True
                )
            )

            decision = engine.final_decision(
                closure_result,
                timestamp
            )

        require(
            decision["final_status"] == "ALERT",
            "Expected sustained closure ALERT."
        )

        require(
            sound_started.wait(timeout=2.0),
            "Decision did not activate audio."
        )

        require(
            wait_until(
                lambda: controller.get_statistics()[
                    "successful_beeps"
                ] >= 1
            ),
            "Simulated beep did not complete."
        )

        print(
            "[PASS] ALERT activates the audio worker."
        )

        # ----------------------------------------------------
        # TEST 4 - RECOVERY
        # ----------------------------------------------------

        closure_result = closure_monitor.update(
            timestamp=2.4,
            ear=open_ear,
            valid_measurement=True
        )

        decision = engine.final_decision(
            closure_result,
            2.4
        )

        require(
            decision["final_status"] != "ALERT",
            "Recovery did not clear ALERT."
        )

        count_after_recovery = (
            controller.get_statistics()[
                "beep_attempts"
            ]
        )

        time.sleep(0.5)

        require(
            controller.get_statistics()[
                "beep_attempts"
            ] == count_after_recovery,
            "Audio continued after recovery."
        )

        print(
            "[PASS] Eye reopening stops further audio."
        )

        # ----------------------------------------------------
        # TEST 5 - MISSING MEASUREMENT
        # ----------------------------------------------------

        closure_result = closure_monitor.update(
            timestamp=2.5,
            ear=None,
            valid_measurement=False
        )

        decision = engine.final_decision(
            closure_result,
            2.5
        )

        require(
            decision["final_status"]
            == "INSUFFICIENT_DATA",
            "Missing measurement status incorrect."
        )

        time.sleep(0.4)

        require(
            controller.get_statistics()[
                "beep_attempts"
            ] == count_after_recovery,
            "Missing measurement generated audio."
        )

        print(
            "[PASS] Missing measurements remain silent."
        )

    finally:

        ACTIVE_AUDIO_CONTROLLER = None

        shutdown_successful = controller.close()

    require(
        shutdown_successful,
        "Simulated audio worker failed to shut down."
    )

    require(
        not controller.worker_thread.is_alive(),
        "Simulated worker remains active."
    )

    print(
        "[PASS] Integrated audio worker shutdown."
    )

    return {
        "passed": True,
        "simulated_sound_calls": len(simulated_calls),
        "audio_statistics": controller.get_statistics(),
        "actual_audio_played": False
    }


# ============================================================
# 7. INTEGRATION PREFLIGHT
# ============================================================

def preflight():

    print("=" * 65)
    print("REAL-TIME AUDIO INTEGRATION")
    print("=" * 65)

    print(
        "Integration version:",
        INTEGRATION_VERSION
    )

    print(
        "Decision engine version:",
        refined.ENGINE_VERSION
    )

    print(
        "Audio module version:",
        audio_module.AUDIO_MODULE_VERSION
    )

    print("Participant:", PARTICIPANT_ID)

    require(
        refined.ENGINE_VERSION == "2.0",
        "Unexpected decision engine version."
    )

    require(
        audio_module.AUDIO_MODULE_VERSION == "1.0",
        "Unexpected audio module version."
    )

    print("[PASS] Module versions verified.")

    # Run the already validated Program 45 preflight
    # before installing the audio-enabled subclass.

    baseline = (
        refined_monitoring.refined_preflight()
    )

    print("\n--- AUDIO INTEGRATION SMOKE TEST ---")

    test_result = test_audio_integration(
        baseline
    )

    require(
        test_result["passed"],
        "Audio integration test failed."
    )

    print("\n--- AUDIO CONFIGURATION ---")

    print(
        "Frequency:",
        audio_module.DEFAULT_FREQUENCY,
        "Hz"
    )

    print(
        "Beep duration:",
        audio_module.DEFAULT_DURATION_MS,
        "ms"
    )

    print(
        "Repeat interval:",
        audio_module.DEFAULT_REPEAT_INTERVAL,
        "seconds"
    )

    print("Audio activation: ALERT only")

    print("Audio execution: Background thread")

    print("Log directory:", AUDIO_LOGS)

    print("Results directory:", AUDIO_RESULTS)

    print("Actual audio played: No")

    print("Webcam opened: No")

    print(
        "\nALL AUDIO INTEGRATION CHECKS PASSED"
    )

    return baseline


# ============================================================
# 8. SAVE LIVE AUDIO EVIDENCE
# ============================================================

def save_live_audio_report(
    baseline,
    controller,
    shutdown_successful,
    existing_summaries,
    integration_start,
    monitoring_error
):

    statistics = controller.get_statistics()

    audio_events = controller.get_events()

    new_summaries = sorted(
        set(
            AUDIO_RESULTS.glob(
                "live_monitoring_summary_*.json"
            )
        ) - existing_summaries
    )

    monitoring_summary = None
    monitoring_summary_path = None

    if len(new_summaries) == 1:

        monitoring_summary_path = (
            new_summaries[0]
        )

        with monitoring_summary_path.open(
            "r",
            encoding="utf-8"
        ) as file:

            monitoring_summary = json.load(file)

        session_id = monitoring_summary[
            "session_id"
        ]

    else:

        session_id = datetime.now().strftime(
            "%Y%m%d_%H%M%S_%f"
        )

    audio_event_path = AUDIO_LOGS / (
        f"audio_events_{session_id}.json"
    )

    audio_report_path = AUDIO_RESULTS / (
        f"audio_integration_summary_{session_id}.json"
    )

    save_json(
        audio_event_path,
        {
            "session_id": session_id,
            "participant_id": PARTICIPANT_ID,
            "audio_events": audio_events
        }
    )

    average_fps = None

    if monitoring_summary is not None:

        duration = monitoring_summary[
            "duration_seconds"
        ]

        if duration > 0:

            average_fps = (
                monitoring_summary["total_frames"]
                / duration
            )

    report = {
        "session_id": session_id,

        "participant_id": PARTICIPANT_ID,

        "recording_type":
            "EXPERIMENTAL_AUDIO_ENABLED_MONITORING",

        "integration_version":
            INTEGRATION_VERSION,

        "decision_engine_version":
            refined.ENGINE_VERSION,

        "audio_module_version":
            audio_module.AUDIO_MODULE_VERSION,

        "audible_alert_enabled": True,

        "audio_activation_rule": "ALERT_ONLY",

        "audio_statistics": statistics,

        "audio_event_count": len(audio_events),

        "audio_worker_shutdown_successful":
            shutdown_successful,

        "audio_worker_alive":
            controller.worker_thread.is_alive()
            if controller.worker_thread is not None
            else False,

        "audio_event_file":
            str(audio_event_path),

        "monitoring_summary_file":
            str(monitoring_summary_path)
            if monitoring_summary_path is not None
            else None,

        "monitoring_summary_available":
            monitoring_summary is not None,

        "monitoring_summary_candidates":
            len(new_summaries),

        "average_processing_fps":
            average_fps,

        "valid_frame_percentage":
            monitoring_summary.get(
                "valid_frame_percentage"
            )
            if monitoring_summary is not None
            else None,

        "monitoring_error": monitoring_error,

        "integration_elapsed_seconds":
            time.monotonic() - integration_start,

        "physical_sound_confirmation_required":
            statistics["successful_beeps"] > 0,

        "clinical_validation": False,

        "driving_validation": False
    }

    save_json(
        audio_report_path,
        report
    )

    # Program 43 originally reports audio disabled.
    # Update only the newly created Audio_V1 summary
    # to reflect the actual integration configuration.

    if monitoring_summary is not None:

        monitoring_summary[
            "audible_alert_enabled"
        ] = True

        monitoring_summary[
            "recording_type"
        ] = "EXPERIMENTAL_AUDIO_ENABLED_MONITORING"

        monitoring_summary[
            "decision_engine_version"
        ] = refined.ENGINE_VERSION

        monitoring_summary[
            "audio_integration_version"
        ] = INTEGRATION_VERSION

        monitoring_summary[
            "audio_statistics"
        ] = statistics

        monitoring_summary[
            "audio_worker_shutdown_successful"
        ] = shutdown_successful

        monitoring_summary[
            "audio_report_file"
        ] = str(audio_report_path)

        monitoring_summary[
            "audio_event_file"
        ] = str(audio_event_path)

        monitoring_summary[
            "average_processing_fps"
        ] = average_fps

        save_json(
            monitoring_summary_path,
            monitoring_summary
        )

    print("\n" + "=" * 65)

    print("FINAL AUDIO-ENABLED SESSION SUMMARY")

    print("=" * 65)

    print("Participant:", PARTICIPANT_ID)

    print("Session:", session_id)

    print("Audible alert enabled: Yes")

    print(
        "ALERT episodes:",
        statistics["alert_episodes"]
    )

    print(
        "Beep attempts:",
        statistics["beep_attempts"]
    )

    print(
        "Successful beeps:",
        statistics["successful_beeps"]
    )

    print(
        "Failed beeps:",
        statistics["failed_beeps"]
    )

    print(
        "Last audio error:",
        statistics["last_error"]
    )

    print(
        "Audio worker shutdown:",
        shutdown_successful
    )

    if average_fps is not None:

        print(
            f"Average processing FPS: "
            f"{average_fps:.2f}"
        )

    if monitoring_summary is not None:

        print(
            "Valid frame percentage:",
            monitoring_summary[
                "valid_frame_percentage"
            ]
        )

        print(
            "Baseline unchanged:",
            monitoring_summary[
                "baseline_unchanged"
            ]
        )

        print(
            "Participant profile unchanged:",
            monitoring_summary[
                "profile_unchanged"
            ]
        )

    else:

        print(
            "[WARNING] Unique monitoring summary "
            "could not be identified."
        )

    print(
        "\nAudio events saved:",
        audio_event_path
    )

    print(
        "Audio report saved:",
        audio_report_path
    )

    if monitoring_summary_path is not None:

        print(
            "Updated monitoring summary:",
            monitoring_summary_path
        )

    if statistics["successful_beeps"] > 0:

        print(
            "Manual sound confirmation required."
        )

    return report


# ============================================================
# 9. LIVE AUDIO-ENABLED MONITORING
# ============================================================

def run_audio_live(
    baseline,
    duration,
    camera_index
):

    global ACTIVE_AUDIO_CONTROLLER

    AUDIO_LOGS.mkdir(
        parents=True,
        exist_ok=True
    )

    AUDIO_RESULTS.mkdir(
        parents=True,
        exist_ok=True
    )

    existing_summaries = set(
        AUDIO_RESULTS.glob(
            "live_monitoring_summary_*.json"
        )
    )

    controller = AudioAlertController()

    integration_start = time.monotonic()

    monitoring_error = None

    shutdown_successful = False

    baseline_path = Path(
        baseline["baseline_path"]
    )

    profile_path = (
        baseline_path.parent / "profile.json"
    )

    baseline_hash_before = file_hash(
        baseline_path
    )

    profile_hash_before = file_hash(
        profile_path
    )

    ACTIVE_AUDIO_CONTROLLER = controller

    try:

        controller.start()

        monitoring.DecisionEngine = (
            AudioEnabledDecisionEngine
        )

        monitoring.build_dashboard = (
            audio_dashboard
        )

        print("\n" + "=" * 65)

        print("AUDIO-ENABLED LIVE MONITORING")

        print("=" * 65)

        print("Audible alert enabled: Yes")

        print("Audio worker started: Yes")

        print("Audio activation: ALERT only")

        print(
            "Press Q or ESC to stop monitoring."
        )

        monitoring.run_live(
            baseline,
            duration,
            camera_index
        )

    except BaseException as error:

        monitoring_error = (
            f"{type(error).__name__}: {error}"
        )

        raise

    finally:

        # Stop new audio requests before cleanup.

        ACTIVE_AUDIO_CONTROLLER = None

        try:

            controller.update("NORMAL")

        finally:

            shutdown_successful = (
                controller.close()
            )

        report = save_live_audio_report(
            baseline,
            controller,
            shutdown_successful,
            existing_summaries,
            integration_start,
            monitoring_error
        )

        baseline_unchanged = (
            file_hash(baseline_path)
            == baseline_hash_before
        )

        profile_unchanged = (
            file_hash(profile_path)
            == profile_hash_before
        )

        print(
            "\nIndependent baseline integrity:",
            baseline_unchanged
        )

        print(
            "Independent profile integrity:",
            profile_unchanged
        )

        require(
            baseline_unchanged,
            "Personalized baseline was modified."
        )

        require(
            profile_unchanged,
            "Participant profile was modified."
        )

        require(
            shutdown_successful,
            "Audio worker shutdown failed."
        )

        require(
            report["monitoring_summary_available"],
            "Live monitoring summary unavailable."
        )


# ============================================================
# 10. MAIN PROGRAM
# ============================================================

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

    for path in PROTECTED_FILES:

        require(
            path.is_file(),
            f"Required source file missing: {path}"
        )

    hashes_before = {
        path: file_hash(path)
        for path in PROTECTED_FILES
    }

    runtime_names = [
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

    original_settings = {
        name: getattr(monitoring, name)
        for name in runtime_names
    }

    try:

        # Reuse the existing refined configuration.

        refined_monitoring.configure_monitoring()

        # Keep audio-enabled experiments separate.

        monitoring.LOGS = AUDIO_LOGS

        monitoring.RESULTS = AUDIO_RESULTS

        monitoring.WINDOW_NAME = (
            "Personalized Drowsiness Monitoring"
            " - Audio V1.0"
        )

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

        run_audio_live(
            baseline,
            args.duration,
            args.camera
        )

    finally:

        # Restore original runtime configuration.

        for name, value in original_settings.items():

            setattr(
                monitoring,
                name,
                value
            )

        print("\n" + "=" * 65)

        print("SOURCE FILE INTEGRITY VERIFICATION")

        print("=" * 65)

        all_unchanged = True

        for path in PROTECTED_FILES:

            unchanged = (
                path.is_file()
                and file_hash(path)
                == hashes_before[path]
            )

            print(
                f"{path.name}: {unchanged}"
            )

            all_unchanged = (
                all_unchanged and unchanged
            )

        print(
            "\nAll source files unchanged:",
            all_unchanged
        )

        require(
            all_unchanged,
            "Source file integrity check failed."
        )


if __name__ == "__main__":

    main()


#python -m py_compile src/49_realtime_audio_integration.py
#python src/49_realtime_audio_integration.py --mode preflight
#python src/49_realtime_audio_integration.py --mode live --duration 60