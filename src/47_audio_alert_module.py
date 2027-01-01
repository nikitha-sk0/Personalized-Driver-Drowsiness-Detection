import threading
import time
import winsound
from datetime import datetime


# ============================================================
# AUDIO CONFIGURATION
# ============================================================

AUDIO_MODULE_VERSION = "1.0"

DEFAULT_FREQUENCY = 1000
DEFAULT_DURATION_MS = 500
DEFAULT_REPEAT_INTERVAL = 2.0

VALID_STATUSES = {
    "WARMING_UP",
    "NORMAL",
    "WARNING",
    "ALERT",
    "INSUFFICIENT_DATA"
}


# ============================================================
# AUDIO ALERT CONTROLLER
# ============================================================

class AudioAlertController:

    def __init__(
        self,
        frequency=DEFAULT_FREQUENCY,
        duration_ms=DEFAULT_DURATION_MS,
        repeat_interval=DEFAULT_REPEAT_INTERVAL,
        enabled=True,
        sound_function=None
    ):

        # Validate configuration

        if not isinstance(frequency, int):
            raise ValueError("Frequency must be an integer.")

        if not 37 <= frequency <= 32767:
            raise ValueError("Invalid beep frequency.")

        if not isinstance(duration_ms, int):
            raise ValueError("Duration must be an integer.")

        if duration_ms <= 0:
            raise ValueError("Beep duration must be positive.")

        if not 0 < repeat_interval < float("inf"):
            raise ValueError("Invalid repeat interval.")

        if repeat_interval < duration_ms / 1000:
            raise ValueError(
                "Repeat interval must not be shorter "
                "than beep duration."
            )

        self.frequency = frequency
        self.duration_ms = duration_ms
        self.repeat_interval = repeat_interval
        self.enabled = bool(enabled)

        # Injectable sound function for future automated testing

        self.sound_function = (
            sound_function
            if sound_function is not None
            else winsound.Beep
        )

        # Thread synchronization

        self.condition = threading.Condition()

        self.worker_thread = None

        # Controller state

        self.current_status = "WARMING_UP"
        self.running = False
        self.closed = False
        self.playing = False

        self.last_beep_start = None

        # Audio statistics

        self.alert_episodes = 0
        self.beep_attempts = 0
        self.successful_beeps = 0
        self.failed_beeps = 0

        self.last_error = None

        self.audio_events = []


    # ========================================================
    # INTERNAL EVENT RECORDING
    # ========================================================

    def _record_event_locked(self, event_type, **details):

        event = {
            "timestamp": datetime.now().isoformat(),
            "event_type": event_type,
            **details
        }

        self.audio_events.append(event)


    # ========================================================
    # START AUDIO WORKER
    # ========================================================

    def start(self):

        with self.condition:

            if self.closed:
                raise RuntimeError(
                    "Audio controller has already been closed."
                )

            if self.running:
                return

            self.running = True

            self.worker_thread = threading.Thread(
                target=self._audio_worker,
                name="DrowsinessAudioWorker",
                daemon=True
            )

            self.worker_thread.start()

            self._record_event_locked(
                "AUDIO_WORKER_STARTED"
            )

            self.condition.notify_all()


    # ========================================================
    # UPDATE SYSTEM STATUS
    # ========================================================

    def update(self, status):

        if status not in VALID_STATUSES:

            raise ValueError(
                f"Unsupported system status: {status}"
            )

        with self.condition:

            if self.closed:
                raise RuntimeError(
                    "Audio controller is closed."
                )

            previous_status = self.current_status

            if status == previous_status:
                return

            self.current_status = status

            self._record_event_locked(
                "STATUS_CHANGED",
                previous_status=previous_status,
                current_status=status
            )

            # New ALERT episode

            if (
                status == "ALERT"
                and previous_status != "ALERT"
            ):

                self.alert_episodes += 1

                self._record_event_locked(
                    "ALERT_EPISODE_STARTED",
                    episode_number=self.alert_episodes
                )

            # Recovery from ALERT

            elif (
                previous_status == "ALERT"
                and status != "ALERT"
            ):

                self._record_event_locked(
                    "ALERT_EPISODE_ENDED",
                    recovery_status=status
                )

            self.condition.notify_all()


    # ========================================================
    # ENABLE OR DISABLE AUDIO
    # ========================================================

    def set_enabled(self, enabled):

        with self.condition:

            if self.closed:
                raise RuntimeError(
                    "Audio controller is closed."
                )

            self.enabled = bool(enabled)

            self._record_event_locked(
                "AUDIO_CONFIGURATION_CHANGED",
                enabled=self.enabled
            )

            self.condition.notify_all()


    # ========================================================
    # BACKGROUND AUDIO WORKER
    # ========================================================

    def _audio_worker(self):

        while True:

            with self.condition:

                # Wait until an audible alert is required

                while self.running:

                    audio_required = (
                        self.enabled
                        and self.current_status == "ALERT"
                    )

                    if not audio_required:

                        self.condition.wait()
                        continue

                    now = time.monotonic()

                    # Enforce minimum interval between beeps

                    if self.last_beep_start is not None:

                        elapsed = (
                            now - self.last_beep_start
                        )

                        remaining = (
                            self.repeat_interval - elapsed
                        )

                        if remaining > 0:

                            self.condition.wait(
                                timeout=remaining
                            )

                            continue

                    break

                if not self.running:
                    return

                self.playing = True
                self.last_beep_start = time.monotonic()

                self.beep_attempts += 1

                beep_number = self.beep_attempts

                self._record_event_locked(
                    "BEEP_STARTED",
                    beep_number=beep_number,
                    frequency=self.frequency,
                    duration_ms=self.duration_ms
                )

            # IMPORTANT:
            # Play audio outside the synchronization lock.
            # The main monitoring thread remains free.

            error_message = None

            try:

                self.sound_function(
                    self.frequency,
                    self.duration_ms
                )

            except Exception as error:

                error_message = str(error)

            finally:

                with self.condition:

                    self.playing = False

                    if error_message is None:

                        self.successful_beeps += 1

                        self._record_event_locked(
                            "BEEP_COMPLETED",
                            beep_number=beep_number
                        )

                    else:

                        self.failed_beeps += 1
                        self.last_error = error_message

                        self._record_event_locked(
                            "BEEP_FAILED",
                            beep_number=beep_number,
                            error=error_message
                        )

                    self.condition.notify_all()


    # ========================================================
    # GET AUDIO STATISTICS
    # ========================================================

    def get_statistics(self):

        with self.condition:

            return {
                "audio_module_version": (
                    AUDIO_MODULE_VERSION
                ),
                "enabled": self.enabled,
                "current_status": self.current_status,
                "worker_running": self.running,
                "currently_playing": self.playing,
                "closed": self.closed,
                "frequency_hz": self.frequency,
                "duration_ms": self.duration_ms,
                "repeat_interval_seconds": (
                    self.repeat_interval
                ),
                "alert_episodes": self.alert_episodes,
                "beep_attempts": self.beep_attempts,
                "successful_beeps": self.successful_beeps,
                "failed_beeps": self.failed_beeps,
                "last_error": self.last_error
            }


    # ========================================================
    # GET AUDIO EVENT HISTORY
    # ========================================================

    def get_events(self):

        with self.condition:

            return [
                event.copy()
                for event in self.audio_events
            ]


    # ========================================================
    # SAFE SHUTDOWN
    # ========================================================

    def close(self):

        with self.condition:

            if not self.closed:

                self.running = False
                self.closed = True

                self._record_event_locked(
                    "AUDIO_SHUTDOWN_REQUESTED"
                )

                self.condition.notify_all()

            worker = self.worker_thread

        if worker is not None:

            if worker is threading.current_thread():
                return False

            worker.join(
                timeout=max(
                    2.0,
                    self.duration_ms / 1000 + 1.0
                )
            )

            if worker.is_alive():
                return False

        return True


# ============================================================
# MODULE PREFLIGHT
# ============================================================

def main():

    print("=" * 65)
    print("NON-BLOCKING AUDIO ALERT MODULE")
    print("=" * 65)

    print(
        f"Module version: {AUDIO_MODULE_VERSION}"
    )

    controller = AudioAlertController()

    try:

        print("\n--- AUDIO CONFIGURATION ---")

        print(
            f"Frequency: {controller.frequency} Hz"
        )

        print(
            f"Duration: {controller.duration_ms} ms"
        )

        print(
            "Repeat interval: "
            f"{controller.repeat_interval} seconds"
        )

        print(
            f"Audio enabled: {controller.enabled}"
        )

        print("\n--- MODULE PREFLIGHT ---")

        print("[PASS] Audio controller initialized.")

        controller.start()

        print("[PASS] Background audio worker started.")

        controller.update("NORMAL")

        time.sleep(0.1)

        statistics = controller.get_statistics()

        assert statistics["beep_attempts"] == 0

        print("[PASS] NORMAL status remains silent.")

        controller.update("WARNING")

        time.sleep(0.1)

        statistics = controller.get_statistics()

        assert statistics["beep_attempts"] == 0

        print("[PASS] WARNING status remains silent.")

        controller.update("INSUFFICIENT_DATA")

        time.sleep(0.1)

        statistics = controller.get_statistics()

        assert statistics["beep_attempts"] == 0

        print(
            "[PASS] INSUFFICIENT_DATA remains silent."
        )

    finally:

        shutdown_successful = controller.close()

    if not shutdown_successful:

        raise RuntimeError(
            "Audio worker did not shut down."
        )

    print("[PASS] Audio worker shut down safely.")

    print("\n--- FINAL STATISTICS ---")

    statistics = controller.get_statistics()

    for key, value in statistics.items():

        print(f"{key}: {value}")

    print("\nALL AUDIO MODULE PREFLIGHT CHECKS PASSED")

    print("Webcam opened: No")
    print("Actual beeps played: 0")
    print("Baseline modified: No")
    print("Participant profile modified: No")


if __name__ == "__main__":

    main()

#python -m py_compile src/47_audio_alert_module.py
#python src/47_audio_alert_module.py