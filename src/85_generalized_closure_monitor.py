import math
import csv
import argparse
import importlib

from pathlib import Path


original = importlib.import_module("42_decision_engine")

OriginalClosureMonitor = original.ContinuousClosureMonitor

ROOT = Path(__file__).resolve().parent.parent


class ContinuousClosureMonitor(OriginalClosureMonitor):

    def __init__(
        self,
        closed_threshold,
        open_threshold,
        max_frame_gap=0.2
    ):

        closed_threshold = float(closed_threshold)
        open_threshold = float(open_threshold)
        max_frame_gap = float(max_frame_gap)

        if not (
            math.isfinite(closed_threshold)
            and math.isfinite(open_threshold)
            and 0 <= closed_threshold < open_threshold
        ):
            raise ValueError("Invalid personalized thresholds.")

        if not (
            math.isfinite(max_frame_gap)
            and max_frame_gap > 0
        ):
            raise ValueError("Invalid maximum frame gap.")

        super().__init__(
            closed_threshold=closed_threshold,
            max_frame_gap=max_frame_gap
        )

        self.open_threshold = open_threshold

    def update(
        self,
        timestamp,
        ear,
        valid_measurement=True
    ):

        valid_ear = (
            valid_measurement
            and isinstance(ear, (int, float))
            and not isinstance(ear, bool)
            and math.isfinite(ear)
            and ear >= 0
        )

        valid_timestamp = (
            isinstance(timestamp, (int, float))
            and math.isfinite(timestamp)
        )

        if not valid_timestamp:
            self.reset()

            return {
                "status": "INSUFFICIENT_DATA",
                "closure_duration_seconds": None
            }

        if not valid_ear:
            return super().update(
                timestamp,
                None,
                False
            )

        continuous_measurement = (
            self.previous_timestamp is not None
            and 0 < (
                timestamp - self.previous_timestamp
            ) <= self.max_frame_gap
        )

        closure_active = (
            self.closure_start is not None
        )

        # Preserve an established closure when EAR
        # fluctuates between the two thresholds.
        if (
            closure_active
            and continuous_measurement
            and self.closed_threshold < ear
            < self.open_threshold
        ):
            effective_ear = self.closed_threshold

        else:
            effective_ear = ear

        return super().update(
            timestamp,
            effective_ear,
            valid_measurement
        )


def run_unit_tests():

    print("\nGENERALIZED CLOSURE MONITOR TESTS")
    print("=" * 60)

    passed = 0
    total = 0

    def check(name, condition):

        nonlocal passed, total

        total += 1

        if condition:
            passed += 1
            print(f"[PASS] {name}")

        else:
            print(f"[FAIL] {name}")

    def new_monitor():

        return ContinuousClosureMonitor(
            closed_threshold=0.13,
            open_threshold=0.22,
            max_frame_gap=0.2
        )

    # Test 1: Normal open eyes.
    monitor = new_monitor()

    result = monitor.update(0.0, 0.28)

    check(
        "Normal open eyes",
        result["status"] == "NO_SUSTAINED_CLOSURE"
    )

    # Test 2: Intermediate EAR cannot initiate closure.
    monitor = new_monitor()

    for i in range(31):
        result = monitor.update(i / 10, 0.17)

    check(
        "Intermediate EAR alone does not start closure",
        result["status"] == "NO_SUSTAINED_CLOSURE"
    )

    # Test 3: Normal short blink.
    monitor = new_monitor()

    monitor.update(0.0, 0.28)
    monitor.update(0.1, 0.10)
    result = monitor.update(0.2, 0.28)

    check(
        "Normal blink does not generate alert",
        result["status"] == "NO_SUSTAINED_CLOSURE"
    )

    # Test 4: Continuous closure warning.
    monitor = new_monitor()

    for i in range(12):
        result = monitor.update(i / 10, 0.10)

    check(
        "One-second closure warning",
        result["status"] == "CLOSURE_WARNING"
    )

    # Test 5: Continuous closure alert.
    monitor = new_monitor()

    for i in range(22):
        result = monitor.update(i / 10, 0.10)

    check(
        "Two-second closure alert",
        result["status"] == "CLOSURE_ALERT"
    )

    # Test 6: Fluctuating closed-eye measurements.
    monitor = new_monitor()

    for i in range(31):

        ear = 0.10 if i % 2 == 0 else 0.16

        result = monitor.update(i / 10, ear)

    check(
        "Closure preserved during EAR fluctuations",
        result["status"] == "CLOSURE_ALERT"
    )

    # Test 7: Confirmed reopening.
    result = monitor.update(3.1, 0.28)

    check(
        "Confirmed reopening resets alert",
        result["status"] == "NO_SUSTAINED_CLOSURE"
        and result["closure_duration_seconds"] == 0
    )

    # Test 8: Missing measurement.
    monitor = new_monitor()

    monitor.update(0.0, 0.10)

    result = monitor.update(0.1, None, False)

    check(
        "Missing measurement resets closure",
        result["status"] == "INSUFFICIENT_DATA"
        and monitor.closure_start is None
    )

    # Test 9: Excessive frame gap.
    monitor = new_monitor()

    monitor.update(0.0, 0.10)

    result = monitor.update(0.5, 0.17)

    check(
        "Large frame gap breaks closure continuity",
        result["status"] == "INSUFFICIENT_DATA"
        and monitor.closure_start is None
    )

    # Test 10: Different personalized thresholds.
    monitor = ContinuousClosureMonitor(
        closed_threshold=0.18,
        open_threshold=0.25
    )

    for i in range(31):

        ear = 0.15 if i % 2 == 0 else 0.21

        result = monitor.update(i / 10, ear)

    check(
        "Different participant thresholds supported",
        result["status"] == "CLOSURE_ALERT"
    )

    # Test 11: Invalid threshold ordering.
    rejected = False

    try:
        ContinuousClosureMonitor(
            closed_threshold=0.25,
            open_threshold=0.15
        )

    except ValueError:
        rejected = True

    check(
        "Invalid threshold configuration rejected",
        rejected
    )

    # Test 12: Repeated timestamp.
    monitor = new_monitor()

    monitor.update(0.1, 0.10)

    result = monitor.update(0.1, 0.17)

    check(
        "Repeated timestamp breaks continuity",
        result["status"] == "INSUFFICIENT_DATA"
    )

    print("\n" + "=" * 60)
    print(f"Unit tests passed: {passed}/{total}")

    if passed != total:
        raise RuntimeError("Unit test verification failed.")


def replay_monitor(monitor, rows):

    episodes = []
    active_episode = None
    maximum_duration = 0.0
    mismatches = 0

    for row in rows:

        timestamp = float(row["timestamp_seconds"])

        valid = row["valid_measurement"] == "1"

        ear = None

        if valid and row["average_ear"].strip():
            ear = float(row["average_ear"])

        result = monitor.update(
            timestamp,
            ear,
            valid
        )

        duration = result["closure_duration_seconds"]

        if duration is not None:
            maximum_duration = max(
                maximum_duration,
                duration
            )

        recorded = row.get(
            "closure_duration_seconds", ""
        ).strip()

        if recorded and duration is not None:

            if abs(float(recorded) - duration) > 0.00001:
                mismatches += 1

        if result["status"] == "CLOSURE_ALERT":

            if active_episode is None:

                active_episode = {
                    "alert_start": timestamp,
                    "last_alert": timestamp,
                    "maximum_closure": duration
                }

            else:

                active_episode["last_alert"] = timestamp

                active_episode["maximum_closure"] = max(
                    active_episode["maximum_closure"],
                    duration
                )

        elif active_episode is not None:

            active_episode["recovery_time"] = timestamp

            episodes.append(active_episode)

            active_episode = None

    if active_episode is not None:

        active_episode["recovery_time"] = None

        episodes.append(active_episode)

    return {
        "episodes": episodes,
        "maximum_duration": maximum_duration,
        "duration_mismatches": mismatches
    }


def run_replay(
    frame_file,
    closed_threshold,
    open_threshold,
    max_frame_gap
):

    frame_file = Path(frame_file)

    if not frame_file.is_absolute():
        frame_file = ROOT / frame_file

    with frame_file.open(
        "r",
        encoding="utf-8-sig",
        newline=""
    ) as file:

        rows = list(csv.DictReader(file))

    if not rows:
        raise RuntimeError("Frame file is empty.")

    old_monitor = OriginalClosureMonitor(
        closed_threshold=closed_threshold,
        max_frame_gap=max_frame_gap
    )

    new_monitor = ContinuousClosureMonitor(
        closed_threshold=closed_threshold,
        open_threshold=open_threshold,
        max_frame_gap=max_frame_gap
    )

    old_result = replay_monitor(old_monitor, rows)
    new_result = replay_monitor(new_monitor, rows)

    print("\nOFFLINE CLOSURE MONITOR COMPARISON")
    print("=" * 60)

    print(f"Frames replayed: {len(rows)}")
    print(f"Closed threshold: {closed_threshold}")
    print(f"Open threshold: {open_threshold}")

    print("\nOriginal monitor:")

    print(
        "Alert episodes:",
        len(old_result["episodes"])
    )

    print(
        "Maximum closure duration:",
        round(old_result["maximum_duration"], 4)
    )

    print(
        "Recorded duration mismatches:",
        old_result["duration_mismatches"]
    )

    print("\nGeneralized monitor:")

    print(
        "Alert episodes:",
        len(new_result["episodes"])
    )

    print(
        "Maximum closure duration:",
        round(new_result["maximum_duration"], 4)
    )

    for number, episode in enumerate(
        new_result["episodes"],
        start=1
    ):

        print(f"\nAlert episode {number}")

        print(
            "Alert started:",
            round(episode["alert_start"], 4)
        )

        print(
            "Last alert frame:",
            round(episode["last_alert"], 4)
        )

        print(
            "Maximum closure duration:",
            round(episode["maximum_closure"], 4)
        )

        print(
            "Recovery time:",
            episode["recovery_time"]
        )

    print("\nOffline replay completed.")
    print("No participant files modified.")
    print("No baseline files modified.")
    print("No live runtime changes.")
    print("No physical audio played.")
    print("Clinical validation: False")


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--mode",
        choices=["test", "replay"],
        default="test"
    )

    parser.add_argument("--frames")

    parser.add_argument(
        "--closed",
        type=float
    )

    parser.add_argument(
        "--open",
        type=float
    )

    parser.add_argument(
        "--gap",
        type=float,
        default=0.2
    )

    args = parser.parse_args()

    run_unit_tests()

    if args.mode == "replay":

        if (
            args.frames is None
            or args.closed is None
            or args.open is None
        ):
            parser.error(
                "Replay requires --frames, --closed and --open."
            )

        run_replay(
            args.frames,
            args.closed,
            args.open,
            args.gap
        )


if __name__ == "__main__":
    main()