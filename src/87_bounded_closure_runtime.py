import argparse
import importlib
import hashlib
import json
import math

from pathlib import Path
from datetime import datetime
from contextlib import contextmanager


ROOT = Path(__file__).resolve().parent.parent

runtime = importlib.import_module(
    "74_participant_v3_runtime"
)

bounded = importlib.import_module(
    "86_bounded_closure_monitor"
)

monitoring = runtime.monitoring

AMBIGUITY_TOLERANCE = 0.20

RUNTIME_VERSION = "1.0"


def require(condition, message):

    if not condition:
        raise RuntimeError(message)


def digest(path):

    return hashlib.sha256(
        Path(path).read_bytes()
    ).hexdigest()


def build_participant_monitor(data):

    config = data["configuration"]

    closed = float(config["closed_threshold"])
    opened = float(config["open_threshold"])
    gap = float(config["max_frame_gap_seconds"])

    require(
        0 < closed < opened,
        "Invalid personalized thresholds."
    )

    class ParticipantClosureMonitor(
        bounded.ContinuousClosureMonitor
    ):

        def __init__(
            self,
            closed_threshold,
            max_frame_gap=0.2
        ):

            require(
                math.isclose(
                    float(closed_threshold),
                    closed,
                    rel_tol=0,
                    abs_tol=1e-12
                ),
                "Runtime closed threshold mismatch."
            )

            require(
                math.isclose(
                    float(max_frame_gap),
                    gap,
                    rel_tol=0,
                    abs_tol=1e-12
                ),
                "Runtime maximum frame gap mismatch."
            )

            super().__init__(
                closed_threshold=closed,
                open_threshold=opened,
                max_frame_gap=gap,
                ambiguity_tolerance=AMBIGUITY_TOLERANCE
            )

    return ParticipantClosureMonitor


@contextmanager
def bounded_runtime(data):

    adapter = build_participant_monitor(data)

    decision_module = runtime.v2.decision_module

    changes = [
        (
            monitoring,
            "ContinuousClosureMonitor",
            adapter
        ),
        (
            decision_module,
            "ContinuousClosureMonitor",
            adapter
        )
    ]

    saved = [
        (module, name, getattr(module, name))
        for module, name, value in changes
    ]

    try:

        for module, name, value in changes:

            setattr(module, name, value)

        require(
            monitoring.ContinuousClosureMonitor
            is decision_module.ContinuousClosureMonitor,
            "Closure monitor identity mismatch."
        )

        require(
            issubclass(
                monitoring.ContinuousClosureMonitor,
                bounded.ContinuousClosureMonitor
            ),
            "Bounded monitor connection failed."
        )

        yield adapter

    finally:

        for module, name, value in reversed(saved):

            setattr(module, name, value)

        require(
            all(
                getattr(module, name) is value
                for module, name, value in saved
            ),
            "Closure monitor restoration failed."
        )


def verify_bounded_runtime(data):

    config = data["configuration"]

    closed = float(config["closed_threshold"])
    opened = float(config["open_threshold"])
    gap = float(config["max_frame_gap_seconds"])

    checks = []

    def check(name, condition):

        passed = bool(condition)

        checks.append({
            "name": name,
            "passed": passed
        })

        print(
            f"[{'PASS' if passed else 'FAIL'}] "
            f"{name}"
        )

    def new_monitor():

        return monitoring.ContinuousClosureMonitor(
            closed_threshold=closed,
            max_frame_gap=gap
        )

    print("\nBOUNDED RUNTIME VERIFICATION")
    print("=" * 65)

    monitor = new_monitor()

    check(
        "Bounded monitor connected",
        isinstance(
            monitor,
            bounded.ContinuousClosureMonitor
        )
    )

    check(
        "Runtime closure class identity preserved",
        monitoring.ContinuousClosureMonitor
        is runtime.v2.decision_module.ContinuousClosureMonitor
    )

    check(
        "Personalized closed threshold loaded",
        monitor.closed_threshold == closed
    )

    check(
        "Personalized open threshold loaded",
        monitor.open_threshold == opened
    )

    check(
        "Maximum frame gap preserved",
        monitor.max_frame_gap == gap
    )

    check(
        "Ambiguity tolerance configured",
        monitor.ambiguity_tolerance
        == AMBIGUITY_TOLERANCE
    )

    low = closed * 0.8
    middle = (closed + opened) / 2
    high = opened + 0.05

    step = min(
        0.05,
        gap / 4,
        AMBIGUITY_TOLERANCE / 4
    )

    # Normal open eyes.

    result = monitor.update(0.0, high)

    check(
        "Normal open eyes produce no alert",
        result["status"]
        == "NO_SUSTAINED_CLOSURE"
    )

    # Short blink.

    monitor = new_monitor()

    monitor.update(0.0, high)
    monitor.update(step, low)

    result = monitor.update(
        step * 2,
        high
    )

    check(
        "Short blink produces no alert",
        result["status"]
        == "NO_SUSTAINED_CLOSURE"
    )

    # Intermediate EAR alone.

    monitor = new_monitor()

    for i in range(
        math.ceil(3.0 / step) + 1
    ):

        result = monitor.update(
            i * step,
            middle
        )

    check(
        "Intermediate EAR cannot initiate closure",
        result["status"]
        == "NO_SUSTAINED_CLOSURE"
    )

    # Sustained closure with brief fluctuations.

    monitor = new_monitor()

    for i in range(
        math.ceil(3.0 / step) + 1
    ):

        timestamp = i * step

        ear = low if i % 2 == 0 else middle

        result = monitor.update(
            timestamp,
            ear
        )

    check(
        "Fluctuating closure generates alert",
        result["status"] == "CLOSURE_ALERT"
    )

    # Verify the existing decision engine receives
    # the corrected closure result.

    decision = monitoring.DecisionEngine()

    final_result = decision.final_decision(
        result,
        timestamp
    )

    check(
        "Existing decision engine receives closure alert",
        final_result["final_status"] == "ALERT"
        and final_result["reason"]
        == "SUSTAINED_EYE_CLOSURE"
    )

    # Reopening.

    timestamp += step

    result = monitor.update(
        timestamp,
        high
    )

    final_result = decision.final_decision(
        result,
        timestamp
    )

    check(
        "Reopening clears immediate closure alert",
        result["status"]
        == "NO_SUSTAINED_CLOSURE"
        and final_result["final_status"] != "ALERT"
    )

    # Prolonged ambiguity.

    monitor = new_monitor()

    monitor.update(0.0, low)

    for i in range(
        1,
        math.ceil(3.0 / step) + 1
    ):

        result = monitor.update(
            i * step,
            middle
        )

    check(
        "Prolonged ambiguity cancels closure",
        result["status"]
        == "NO_SUSTAINED_CLOSURE"
    )

    # Missing measurement.

    monitor = new_monitor()

    monitor.update(0.0, low)

    result = monitor.update(
        step,
        None,
        False
    )

    check(
        "Missing measurement protection preserved",
        result["status"] == "INSUFFICIENT_DATA"
        and monitor.closure_start is None
    )

    # Excessive frame gap.

    monitor = new_monitor()

    monitor.update(0.0, low)

    result = monitor.update(
        gap + 0.1,
        low
    )

    check(
        "Excessive frame gap protection preserved",
        result["status"] == "INSUFFICIENT_DATA"
        and monitor.closure_start is None
    )

    # Reject incorrect participant thresholds.

    rejected = False

    try:

        monitoring.ContinuousClosureMonitor(
            closed_threshold=closed + 0.01,
            max_frame_gap=gap
        )

    except RuntimeError:

        rejected = True

    check(
        "Incorrect runtime threshold rejected",
        rejected
    )

    # Existing runtime components.

    check(
        "Refined blink detector preserved",
        monitoring.BlinkDetector
        is runtime.v2.refined_detector.BlinkDetector
    )

    check(
        "Recovery-aware observation window preserved",
        monitoring.ObservationWindow
        is runtime.v3.RecoveryObservationWindow
    )

    check(
        "Recovery-aware decision engine preserved",
        monitoring.DecisionEngine
        is runtime.v3.RecoveryAudioDecisionEngine
    )

    check(
        "Existing audio decision connection preserved",
        runtime.audio.AudioEnabledDecisionEngine
        is runtime.v3.RecoveryAudioDecisionEngine
    )

    check(
        "Correct participant baseline remains selected",
        runtime.v3.ACTIVE_BASELINE is data
    )

    check(
        "All eight baseline parameters preserved",
        len(data["statistics"]) == 8
    )

    passed = sum(
        item["passed"] for item in checks
    )

    print("=" * 65)

    print(
        f"Bounded runtime checks: "
        f"{passed}/{len(checks)}"
    )

    require(
        passed == len(checks),
        "Bounded runtime verification failed."
    )

    return checks


def run_preflight(participant_id):

    data, route = runtime.load_baseline(
        participant_id
    )

    protected = {}

    for path in (ROOT / "src").glob("*.py"):

        protected[path] = digest(path)

    for path in (
        ROOT / "baseline"
    ).rglob("*"):

        if path.is_file():

            protected[path] = digest(path)

    baseline_path = Path(
        data["baseline_path"]
    )

    protected[baseline_path] = digest(
        baseline_path
    )

    original_refs = [
        (
            monitoring,
            "ContinuousClosureMonitor",
            monitoring.ContinuousClosureMonitor
        ),
        (
            runtime.v2.decision_module,
            "ContinuousClosureMonitor",
            runtime.v2.decision_module.ContinuousClosureMonitor
        ),
        (
            monitoring,
            "DecisionEngine",
            monitoring.DecisionEngine
        ),
        (
            monitoring,
            "BlinkDetector",
            monitoring.BlinkDetector
        ),
        (
            monitoring,
            "ObservationWindow",
            monitoring.ObservationWindow
        ),
        (
            runtime.audio,
            "AudioEnabledDecisionEngine",
            runtime.audio.AudioEnabledDecisionEngine
        ),
        (
            runtime.v3,
            "ACTIVE_BASELINE",
            runtime.v3.ACTIVE_BASELINE
        ),
        (
            runtime.v3,
            "ACTIVE_WINDOW",
            runtime.v3.ACTIVE_WINDOW
        )
    ]

    with runtime.runtime(data):

        # Verify the existing runtime before replacing
        # its closure monitoring component.

        runtime_checks = (
            runtime.final.verify_live_runtime(data)
        )

        adapter_checks = runtime.v3.run_preflight(
            data
        )

        require(
            all(runtime_checks.values()),
            "Existing runtime verification failed."
        )

        require(
            all(
                item["passed"]
                for item in adapter_checks
            ),
            "Existing adapter verification failed."
        )

        # Apply the new closure monitor temporarily.

        with bounded_runtime(data):

            bounded_checks = verify_bounded_runtime(
                data
            )

        # Verify that the original closure monitor
        # was restored inside the existing runtime.

        require(
            monitoring.ContinuousClosureMonitor
            is runtime.v2.decision_module.ContinuousClosureMonitor,
            "Existing closure connection not restored."
        )

    unchanged = all(
        path.is_file()
        and digest(path) == old_hash
        for path, old_hash in protected.items()
    )

    restored = all(
        getattr(module, name) is value
        for module, name, value in original_refs
    )

    require(
        unchanged,
        "Protected files changed."
    )

    require(
        restored,
        "Original runtime references not restored."
    )

    config = data["configuration"]

    report = {
        "participant_id": participant_id,
        "loader_route": route,
        "baseline_version": data["baseline_version"],
        "baseline_sha256": data["baseline_sha256"],
        "runtime_adapter_version": RUNTIME_VERSION,
        "closure_monitor_version": bounded.MONITOR_VERSION,
        "open_threshold": config["open_threshold"],
        "closed_threshold": config["closed_threshold"],
        "max_frame_gap_seconds":
            config["max_frame_gap_seconds"],
        "ambiguity_tolerance_seconds":
            AMBIGUITY_TOLERANCE,
        "existing_runtime_checks": runtime_checks,
        "existing_adapter_checks": adapter_checks,
        "bounded_runtime_checks": bounded_checks,
        "protected_files_verified": len(protected),
        "protected_files_unchanged": unchanged,
        "original_runtime_restored": restored,
        "preflight_passed": True,
        "webcam_opened": False,
        "physical_audio_played": False,
        "live_runtime_verified": False,
        "clinical_validation": False,
        "driving_validation": False
    }

    folder = (
        ROOT
        / "results"
        / "Bounded_Closure_Runtime"
        / participant_id
    )

    folder.mkdir(
        parents=True,
        exist_ok=True
    )

    report_path = folder / (
        "bounded_runtime_preflight_"
        + datetime.now().strftime(
            "%Y%m%d_%H%M%S_%f"
        )
        + ".json"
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

    print("\n" + "=" * 65)
    print("BOUNDED CLOSURE RUNTIME SUMMARY")
    print("=" * 65)

    print("Participant:", participant_id)
    print("Baseline loader:", route)

    print(
        "Baseline version:",
        data["baseline_version"]
    )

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
        AMBIGUITY_TOLERANCE
    )

    print(
        "Existing runtime checks:",
        sum(runtime_checks.values()),
        "/",
        len(runtime_checks)
    )

    print(
        "Existing adapter checks:",
        sum(
            item["passed"]
            for item in adapter_checks
        ),
        "/",
        len(adapter_checks)
    )

    print(
        "Bounded runtime checks:",
        sum(
            item["passed"]
            for item in bounded_checks
        ),
        "/",
        len(bounded_checks)
    )

    print(
        "Protected files verified:",
        len(protected)
    )

    print(
        "Protected files unchanged:",
        unchanged
    )

    print(
        "Original runtime restored:",
        restored
    )

    print("Webcam opened: False")
    print("Physical audio played: False")
    print("Live runtime verified: False")
    print("Report:", report_path)

    print(
        "BOUNDED CLOSURE RUNTIME PREFLIGHT PASSED"
    )


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--participant",
        required=True
    )

    args = parser.parse_args()

    run_preflight(
        args.participant
    )


if __name__ == "__main__":

    main()