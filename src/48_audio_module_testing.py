import importlib
import json
import time
import threading
from pathlib import Path
from datetime import datetime


# ============================================================
# PROJECT CONFIGURATION
# ============================================================

PROJECT = Path(__file__).resolve().parents[1]
RESULTS = PROJECT / "results"

audio_module = importlib.import_module(
    "47_audio_alert_module"
)

AudioAlertController = (
    audio_module.AudioAlertController
)

TEST_RESULTS = []


# ============================================================
# TEST UTILITIES
# ============================================================

def require(condition, message):

    if not condition:
        raise AssertionError(message)


def wait_until(predicate, timeout=3.0):

    deadline = time.monotonic() + timeout

    while time.monotonic() < deadline:

        if predicate():
            return True

        time.sleep(0.005)

    return predicate()


def run_test(test_id, name, test_function):

    start = time.monotonic()

    try:

        test_function()

        result = {
            "test_id": test_id,
            "name": name,
            "passed": True,
            "error": None
        }

        print(f"[PASS] {test_id} - {name}")

    except Exception as error:

        result = {
            "test_id": test_id,
            "name": name,
            "passed": False,
            "error": str(error)
        }

        print(f"[FAIL] {test_id} - {name}")
        print(f"       {error}")

    result["execution_seconds"] = round(
        time.monotonic() - start,
        6
    )

    TEST_RESULTS.append(result)


# ============================================================
# SIMULATED SOUND FUNCTION
# ============================================================

class FakeSound:

    def __init__(self):

        self.lock = threading.Lock()

        self.calls = []
        self.active_calls = 0
        self.maximum_concurrent_calls = 0

        self.started = threading.Event()

    def __call__(self, frequency, duration_ms):

        with self.lock:

            self.active_calls += 1

            self.maximum_concurrent_calls = max(
                self.maximum_concurrent_calls,
                self.active_calls
            )

            self.calls.append({
                "frequency": frequency,
                "duration_ms": duration_ms,
                "start_time": time.monotonic()
            })

            self.started.set()

        try:

            # Simulate a blocking sound operation

            time.sleep(duration_ms / 1000)

        finally:

            with self.lock:

                self.active_calls -= 1

    def get_calls(self):

        with self.lock:

            return [
                call.copy()
                for call in self.calls
            ]


# ============================================================
# CREATE TEST CONTROLLER
# ============================================================

def create_controller(
    enabled=True,
    duration_ms=50,
    repeat_interval=0.2,
    sound_function=None
):

    fake_sound = FakeSound()

    controller = AudioAlertController(
        frequency=1000,
        duration_ms=duration_ms,
        repeat_interval=repeat_interval,
        enabled=enabled,
        sound_function=(
            sound_function
            if sound_function is not None
            else fake_sound
        )
    )

    controller.start()

    return controller, fake_sound


def close_controller(controller):

    require(
        controller.close(),
        "Audio worker failed to terminate."
    )


# ============================================================
# T01 - INITIAL STATE
# ============================================================

def test_initial_state():

    controller, sound = create_controller()

    try:

        time.sleep(0.1)

        statistics = controller.get_statistics()

        require(
            statistics["current_status"] == "WARMING_UP",
            "Incorrect initial status."
        )

        require(
            statistics["beep_attempts"] == 0,
            "Unexpected initial beep."
        )

    finally:

        close_controller(controller)


# ============================================================
# T02 - SILENT STATUSES
# ============================================================

def test_silent_statuses():

    controller, sound = create_controller()

    try:

        statuses = [
            "NORMAL",
            "WARNING",
            "INSUFFICIENT_DATA",
            "WARMING_UP"
        ]

        for status in statuses:

            controller.update(status)
            time.sleep(0.05)

        require(
            len(sound.get_calls()) == 0,
            "A silent status generated audio."
        )

    finally:

        close_controller(controller)


# ============================================================
# T03 - ALERT ACTIVATION
# ============================================================

def test_alert_activation():

    controller, sound = create_controller()

    try:

        controller.update("ALERT")

        require(
            sound.started.wait(timeout=2),
            "ALERT did not activate audio."
        )

        require(
            wait_until(
                lambda: controller.get_statistics()[
                    "successful_beeps"
                ] >= 1
            ),
            "Beep did not complete."
        )

        controller.update("NORMAL")

        calls = sound.get_calls()

        require(
            calls[0]["frequency"] == 1000,
            "Incorrect frequency."
        )

        require(
            calls[0]["duration_ms"] == 50,
            "Incorrect duration."
        )

    finally:

        close_controller(controller)


# ============================================================
# T04 - REPEATED ALERT UPDATES
# ============================================================

def test_repeated_alert_updates():

    controller, sound = create_controller(
        repeat_interval=1.0
    )

    try:

        controller.update("ALERT")

        require(
            sound.started.wait(timeout=2),
            "Initial beep missing."
        )

        for _ in range(100):

            controller.update("ALERT")

        time.sleep(0.1)

        statistics = controller.get_statistics()

        require(
            statistics["alert_episodes"] == 1,
            "Repeated updates created extra episodes."
        )

        require(
            statistics["beep_attempts"] == 1,
            "Repeated updates generated extra beeps."
        )

    finally:

        close_controller(controller)


# ============================================================
# T05 - SUSTAINED ALERT REPETITION
# ============================================================

def test_sustained_alert():

    controller, sound = create_controller(
        repeat_interval=0.2
    )

    try:

        controller.update("ALERT")

        require(
            wait_until(
                lambda: len(sound.get_calls()) >= 3
            ),
            "Sustained ALERT did not repeat audio."
        )

        controller.update("NORMAL")

        calls = sound.get_calls()

        intervals = [
            calls[i]["start_time"]
            - calls[i - 1]["start_time"]
            for i in range(1, len(calls))
        ]

        require(
            all(interval >= 0.19 for interval in intervals),
            "Beep repetition interval violated."
        )

        require(
            sound.maximum_concurrent_calls == 1,
            "Overlapping beeps detected."
        )

    finally:

        close_controller(controller)


# ============================================================
# T06 - NON-BLOCKING EXECUTION
# ============================================================

def test_non_blocking_execution():

    controller, sound = create_controller(
        duration_ms=500,
        repeat_interval=1.0
    )

    try:

        start = time.monotonic()

        controller.update("ALERT")

        update_duration = time.monotonic() - start

        require(
            update_duration < 0.25,
            "Status update appears blocked by audio."
        )

        require(
            sound.started.wait(timeout=2),
            "Simulated audio did not start."
        )

        operations = 0

        work_start = time.monotonic()

        while time.monotonic() - work_start < 0.1:

            operations += 1
            time.sleep(0.005)

        require(
            operations > 0,
            "Main-thread operations did not continue."
        )

        require(
            controller.get_statistics()[
                "currently_playing"
            ],
            "Audio was not active during main-thread work."
        )

        controller.update("NORMAL")

    finally:

        close_controller(controller)


# ============================================================
# T07 - RECOVERY HANDLING
# ============================================================

def test_recovery():

    controller, sound = create_controller(
        repeat_interval=0.3
    )

    try:

        controller.update("ALERT")

        require(
            sound.started.wait(timeout=2),
            "Initial beep missing."
        )

        controller.update("NORMAL")

        count_after_recovery = (
            controller.get_statistics()["beep_attempts"]
        )

        time.sleep(0.7)

        require(
            controller.get_statistics()["beep_attempts"]
            == count_after_recovery,
            "Audio continued after recovery."
        )

    finally:

        close_controller(controller)


# ============================================================
# T08 - DISABLED AUDIO
# ============================================================

def test_disabled_audio():

    controller, sound = create_controller(
        enabled=False
    )

    try:

        controller.update("ALERT")

        time.sleep(0.3)

        require(
            len(sound.get_calls()) == 0,
            "Disabled controller generated audio."
        )

    finally:

        close_controller(controller)


# ============================================================
# T09 - RE-ENABLE AUDIO
# ============================================================

def test_reenabled_audio():

    controller, sound = create_controller(
        enabled=False
    )

    try:

        controller.update("ALERT")

        time.sleep(0.1)

        controller.set_enabled(True)

        require(
            sound.started.wait(timeout=2),
            "Audio did not resume after enabling."
        )

    finally:

        close_controller(controller)


# ============================================================
# T10 - MISSING MEASUREMENTS
# ============================================================

def test_missing_measurements():

    controller, sound = create_controller(
        repeat_interval=0.3
    )

    try:

        controller.update("ALERT")

        require(
            sound.started.wait(timeout=2),
            "Initial beep missing."
        )

        controller.update("INSUFFICIENT_DATA")

        count = controller.get_statistics()[
            "beep_attempts"
        ]

        time.sleep(0.7)

        require(
            controller.get_statistics()["beep_attempts"]
            == count,
            "Audio continued during missing measurements."
        )

    finally:

        close_controller(controller)


# ============================================================
# T11 - AUDIO FAILURE HANDLING
# ============================================================

def test_audio_failure():

    def failing_sound(frequency, duration_ms):

        raise RuntimeError(
            "Simulated audio device failure"
        )

    controller, sound = create_controller(
        sound_function=failing_sound,
        repeat_interval=1.0
    )

    try:

        controller.update("ALERT")

        require(
            wait_until(
                lambda: controller.get_statistics()[
                    "failed_beeps"
                ] >= 1
            ),
            "Audio failure was not recorded."
        )

        statistics = controller.get_statistics()

        require(
            "Simulated audio device failure"
            in statistics["last_error"],
            "Incorrect error information."
        )

        require(
            statistics["worker_running"],
            "Controller stopped after audio failure."
        )

    finally:

        close_controller(controller)


# ============================================================
# T12 - SAFE SHUTDOWN
# ============================================================

def test_safe_shutdown():

    controller, sound = create_controller(
        duration_ms=200,
        repeat_interval=0.5
    )

    try:

        controller.update("ALERT")

        require(
            sound.started.wait(timeout=2),
            "Audio did not start."
        )

        require(
            controller.close(),
            "Controller failed to close."
        )

        statistics = controller.get_statistics()

        require(
            statistics["closed"],
            "Controller not marked closed."
        )

        require(
            not statistics["worker_running"],
            "Worker still marked running."
        )

        require(
            not controller.worker_thread.is_alive(),
            "Worker thread still alive."
        )

        require(
            not statistics["currently_playing"],
            "Audio still marked playing."
        )

    finally:

        close_controller(controller)


# ============================================================
# T13 - INVALID STATUS
# ============================================================

def test_invalid_status():

    controller, sound = create_controller()

    try:

        rejected = False

        try:

            controller.update("INVALID_STATUS")

        except ValueError:

            rejected = True

        require(
            rejected,
            "Invalid status was accepted."
        )

    finally:

        close_controller(controller)


# ============================================================
# T14 - INVALID CONFIGURATION
# ============================================================

def test_invalid_configuration():

    invalid_configurations = [
        {"frequency": 0},
        {"frequency": 50000},
        {"duration_ms": 0},
        {"repeat_interval": -1},
        {
            "duration_ms": 500,
            "repeat_interval": 0.1
        }
    ]

    for configuration in invalid_configurations:

        rejected = False

        try:

            controller = AudioAlertController(
                **configuration
            )

            controller.close()

        except ValueError:

            rejected = True

        require(
            rejected,
            f"Invalid configuration accepted: "
            f"{configuration}"
        )


# ============================================================
# T15 - CLOSED CONTROLLER PROTECTION
# ============================================================

def test_closed_controller():

    controller, sound = create_controller()

    close_controller(controller)

    operations = [
        controller.start,
        lambda: controller.update("ALERT"),
        lambda: controller.set_enabled(True)
    ]

    for operation in operations:

        rejected = False

        try:

            operation()

        except RuntimeError:

            rejected = True

        require(
            rejected,
            "Closed controller accepted an operation."
        )


# ============================================================
# MAIN TEST EXECUTION
# ============================================================

def main():

    TEST_RESULTS.clear()

    RESULTS.mkdir(
        parents=True,
        exist_ok=True
    )

    print("=" * 65)
    print("AUTOMATED AUDIO MODULE TESTING")
    print("=" * 65)

    print(
        f"Audio module version: "
        f"{audio_module.AUDIO_MODULE_VERSION}"
    )

    print("Sound mode: SIMULATED")
    print("Actual audio playback: Disabled")
    print("Webcam required: No")

    print("\n--- EXECUTING TESTS ---")

    tests = [
        ("T01", "Initial state", test_initial_state),
        ("T02", "Silent statuses", test_silent_statuses),
        ("T03", "ALERT activation", test_alert_activation),
        (
            "T04",
            "Repeated ALERT updates",
            test_repeated_alert_updates
        ),
        (
            "T05",
            "Sustained ALERT repetition",
            test_sustained_alert
        ),
        (
            "T06",
            "Non-blocking execution",
            test_non_blocking_execution
        ),
        ("T07", "Recovery handling", test_recovery),
        ("T08", "Disabled audio", test_disabled_audio),
        ("T09", "Re-enabled audio", test_reenabled_audio),
        (
            "T10",
            "Missing measurements",
            test_missing_measurements
        ),
        (
            "T11",
            "Audio failure handling",
            test_audio_failure
        ),
        ("T12", "Safe shutdown", test_safe_shutdown),
        ("T13", "Invalid status", test_invalid_status),
        (
            "T14",
            "Invalid configuration",
            test_invalid_configuration
        ),
        (
            "T15",
            "Closed controller protection",
            test_closed_controller
        )
    ]

    for test_id, name, test_function in tests:

        run_test(
            test_id,
            name,
            test_function
        )

    passed = sum(
        result["passed"]
        for result in TEST_RESULTS
    )

    total = len(TEST_RESULTS)

    failed = total - passed

    report = {
        "test_type": "AUTOMATED_AUDIO_MODULE_TESTING",
        "generated_at": datetime.now().isoformat(),
        "audio_module_version": (
            audio_module.AUDIO_MODULE_VERSION
        ),
        "sound_mode": "SIMULATED",
        "total_tests": total,
        "passed_tests": passed,
        "failed_tests": failed,
        "all_tests_passed": failed == 0,
        "actual_audio_playback": False,
        "webcam_used": False,
        "baseline_modified": False,
        "participant_profile_modified": False,
        "realtime_integration_validated": False,
        "test_results": TEST_RESULTS
    }

    timestamp = datetime.now().strftime(
        "%Y%m%d_%H%M%S_%f"
    )

    report_file = RESULTS / (
        f"audio_module_tests_{timestamp}.json"
    )

    with report_file.open(
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            report,
            file,
            indent=4
        )

    print("\n" + "=" * 65)
    print("AUDIO MODULE TEST SUMMARY")
    print("=" * 65)

    print(f"Total tests: {total}")
    print(f"Passed tests: {passed}")
    print(f"Failed tests: {failed}")

    print(
        f"Pass percentage: "
        f"{passed / total * 100:.2f}%"
    )

    print(f"\nReport saved: {report_file}")

    print("Actual audio played: No")
    print("Webcam opened: No")
    print("Baseline modified: No")
    print("Participant profile modified: No")

    if failed == 0:

        print("\nALL AUDIO MODULE TESTS PASSED")

    else:

        print("\nAUDIO MODULE TESTS FAILED")

        raise SystemExit(1)


if __name__ == "__main__":

    main()

#python -m py_compile src/48_audio_module_testing.py
#python src/48_audio_module_testing.py