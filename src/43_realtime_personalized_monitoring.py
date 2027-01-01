
import cv2
import mediapipe as mp
import numpy as np

import csv
import json
import math
import time
import hashlib
import argparse
import importlib

from pathlib import Path
from datetime import datetime

from mediapipe.tasks import python
from mediapipe.tasks.python import vision


# ==========================================================
# 1. PROJECT CONFIGURATION
# ==========================================================

PROJECT = Path(__file__).resolve().parents[1]

MODELS = PROJECT / "models"
LOGS = PROJECT / "logs"
RESULTS = PROJECT / "results"

PARTICIPANT_ID = "P001"

LANDMARKER_FILE = (
    MODELS / "face_landmarker.task"
)

RIGHT_EYE = [
    33, 160, 158, 133, 153, 144
]

LEFT_EYE = [
    362, 385, 387, 263, 373, 380
]

WINDOW_NAME = "Personalized Drowsiness Monitoring"

UPDATE_INTERVAL = 5.0


# ==========================================================
# 2. IMPORT EXISTING MODULES
# ==========================================================

detector_module = importlib.import_module(
    "33_corrected_blink_detector"
)

baseline_module = importlib.import_module(
    "38_baseline_loading"
)

deviation_module = importlib.import_module(
    "39_deviation_engine"
)

window_module = importlib.import_module(
    "41_observation_window"
)

decision_module = importlib.import_module(
    "42_decision_engine"
)

BlinkDetector = detector_module.BlinkDetector

load_personalized_baseline = (
    baseline_module.load_personalized_baseline
)

compare_parameters = (
    deviation_module.compare_parameters
)

ObservationWindow = (
    window_module.ObservationWindow
)

DecisionEngine = (
    decision_module.DecisionEngine
)

ContinuousClosureMonitor = (
    decision_module.ContinuousClosureMonitor
)


# ==========================================================
# 3. DISPLAY CONFIGURATION
# ==========================================================

STATUS_COLORS = {

    "NORMAL": (0, 220, 0),

    "WARNING": (0, 200, 255),

    "ALERT": (0, 0, 255),

    "WARMING_UP": (255, 200, 0),

    "INSUFFICIENT_DATA": (180, 180, 180)
}

FEATURE_LABELS = {

    "blink_duration": "Blink duration",

    "eye_closing_time": "Closing time",

    "eye_reopening_time": "Reopening time",

    "closed_eye_time": "Closed-eye time",

    "long_closure_count": "Long closures",

    "blink_rate": "Blink rate",

    "blink_variability": "Blink variability",

    "perclos": "PERCLOS proxy"
}


# ==========================================================
# 4. FILE INTEGRITY
# ==========================================================

def file_hash(path):

    digest = hashlib.sha256()

    with open(path, "rb") as file:

        for block in iter(
            lambda: file.read(65536),
            b""
        ):

            digest.update(block)

    return digest.hexdigest()


# ==========================================================
# 5. EYE LANDMARK EXTRACTION
# ==========================================================

def get_eye_points(
    frame,
    landmarks,
    indices
):

    height, width = frame.shape[:2]

    points = []

    for index in indices:

        landmark = landmarks[index]

        x = landmark.x * width
        y = landmark.y * height

        if not (
            math.isfinite(x)
            and math.isfinite(y)
        ):

            return None

        if not (
            0 <= x < width
            and 0 <= y < height
        ):

            return None

        points.append([x, y])

    return np.array(
        points,
        dtype=np.float32
    )


# ==========================================================
# 6. EAR CALCULATION
# ==========================================================

def calculate_ear(points):

    if points is None:

        return None

    vertical_1 = np.linalg.norm(
        points[1] - points[5]
    )

    vertical_2 = np.linalg.norm(
        points[2] - points[4]
    )

    horizontal = np.linalg.norm(
        points[0] - points[3]
    )

    if horizontal < 2:

        return None

    ear = (
        vertical_1 + vertical_2
    ) / (2.0 * horizontal)

    if not math.isfinite(ear):

        return None

    return float(ear)


# ==========================================================
# 7. DRAW EYE LANDMARKS
# ==========================================================

def draw_eye(frame, points):

    if points is None:

        return

    points = points.astype(np.int32)

    cv2.polylines(
        frame,
        [points],
        True,
        (0, 255, 0),
        1
    )

    for x, y in points:

        cv2.circle(
            frame,
            (int(x), int(y)),
            2,
            (0, 255, 255),
            -1
        )


# ==========================================================
# 8. MEDIAPIPE LANDMARKER
# ==========================================================

def create_landmarker():

    options = vision.FaceLandmarkerOptions(

        base_options=python.BaseOptions(
            model_asset_path=str(
                LANDMARKER_FILE
            )
        ),

        running_mode=(
            vision.RunningMode.VIDEO
        ),

        num_faces=2,

        min_face_detection_confidence=0.5,

        min_face_presence_confidence=0.5,

        min_tracking_confidence=0.5
    )

    return (
        vision.FaceLandmarker
        .create_from_options(options)
    )


# ==========================================================
# 9. DISPLAY HELPER
# ==========================================================

def put_text(
    image,
    text,
    position,
    color=(230, 230, 230),
    scale=0.5,
    thickness=1
):

    cv2.putText(

        image,

        str(text),

        position,

        cv2.FONT_HERSHEY_SIMPLEX,

        scale,

        color,

        thickness,

        cv2.LINE_AA
    )


# ==========================================================
# 10. REAL-TIME DASHBOARD
# ==========================================================

def build_dashboard(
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

    frame = cv2.resize(
        frame,
        (640, 480)
    )

    panel = np.zeros(
        (480, 480, 3),
        dtype=np.uint8
    )

    panel[:] = (28, 28, 28)

    status = decision["final_status"]

    color = STATUS_COLORS.get(
        status,
        (255, 255, 255)
    )

    put_text(
        frame,
        f"Participant: {PARTICIPANT_ID}",
        (15, 25)
    )

    put_text(
        frame,
        f"FPS: {fps:.1f}",
        (15, 50)
    )

    put_text(
        frame,
        f"Faces: {face_count}",
        (15, 75)
    )

    ear_text = (

        f"{average_ear:.4f}"

        if average_ear is not None

        else "N/A"
    )

    put_text(
        frame,
        f"EAR: {ear_text}",
        (15, 100)
    )

    put_text(
        frame,
        f"Eye state: {detector_state}",
        (15, 125)
    )

    cv2.rectangle(
        frame,
        (0, 425),
        (640, 480),
        (20, 20, 20),
        -1
    )

    put_text(
        frame,
        status,
        (15, 460),
        color,
        0.85,
        2
    )

    put_text(
        panel,
        "PERSONALIZED MONITORING",
        (15, 25),
        (255, 255, 255),
        0.65,
        2
    )

    put_text(
        panel,
        f"Elapsed: {elapsed:.1f} seconds",
        (15, 50)
    )

    duration = baseline[
        "reference_duration_seconds"
    ]

    progress = min(
        elapsed / duration,
        1.0
    )

    cv2.rectangle(
        panel,
        (15, 65),
        (465, 80),
        (65, 65, 65),
        -1
    )

    cv2.rectangle(
        panel,
        (15, 65),
        (15 + int(450 * progress), 80),
        (0, 180, 0),
        -1
    )

    put_text(
        panel,
        f"Window: {progress * 100:.1f}%",
        (15, 100)
    )

    closure_duration = decision.get(
        "closure_duration_seconds"
    )

    closure_text = (

        f"{closure_duration:.2f} s"

        if closure_duration is not None

        else "N/A"
    )

    put_text(
        panel,
        f"Continuous closure: {closure_text}",
        (15, 125)
    )

    put_text(
        panel,
        "Parameter",
        (15, 155)
    )

    put_text(
        panel,
        "Baseline",
        (190, 155)
    )

    put_text(
        panel,
        "Current",
        (325, 155)
    )

    features = window_result.get(
        "features", {}
    )

    feature_results = comparison.get(
        "feature_results", {}
    )

    y = 180

    for name, label in FEATURE_LABELS.items():

        reference = baseline[
            "statistics"
        ][name]["mean"]

        current = features.get(name)

        current_text = (

            f"{current:.4f}"

            if current is not None

            else "--"
        )

        classification = feature_results.get(
            name, {}
        ).get("classification")

        feature_color = (
            220, 220, 220
        )

        if classification in {

            "HIGH_DEVIATION",

            "LONG_CLOSURE_INCREASE"

        }:

            feature_color = (
                0, 0, 255
            )

        elif classification == (
            "MODERATE_DEVIATION"
        ):

            feature_color = (
                0, 200, 255
            )

        put_text(
            panel,
            label,
            (15, y)
        )

        put_text(
            panel,
            f"{reference:.4f}",
            (190, y)
        )

        put_text(
            panel,
            current_text,
            (325, y),
            feature_color
        )

        y += 27

    put_text(
        panel,
        f"Persistence: "
        f"{decision['consecutive_high_updates']}",
        (15, 415)
    )

    put_text(
        panel,
        "Experimental prototype - not for driving",
        (15, 445),
        (160, 160, 160),
        0.43
    )

    put_text(
        panel,
        "Press Q or ESC to exit",
        (15, 468),
        (180, 180, 180)
    )

    return np.hstack(
        [frame, panel]
    )


# ==========================================================
# 11. PREFLIGHT VERIFICATION
# ==========================================================

def preflight():

    print("=" * 65)

    print("REAL-TIME INTEGRATION PREFLIGHT")

    print("=" * 65)

    if not LANDMARKER_FILE.is_file():

        raise FileNotFoundError(
            LANDMARKER_FILE
        )

    baseline = load_personalized_baseline(
        PARTICIPANT_ID,
        verbose=False
    )

    configuration = baseline[
        "configuration"
    ]

    detector = BlinkDetector(

        open_threshold=configuration[
            "open_threshold"
        ],

        closed_threshold=configuration[
            "closed_threshold"
        ],

        max_frame_gap=configuration[
            "max_frame_gap_seconds"
        ],

        max_transition_time=configuration[
            "max_transition_seconds"
        ]
    )

    window = ObservationWindow(

        duration=baseline[
            "reference_duration_seconds"
        ],

        max_frame_gap=configuration[
            "max_frame_gap_seconds"
        ]
    )

    decision_engine = DecisionEngine()

    closure_monitor = ContinuousClosureMonitor(

        closed_threshold=configuration[
            "closed_threshold"
        ],

        max_frame_gap=configuration[
            "max_frame_gap_seconds"
        ]
    )

    print("[PASS] MediaPipe model exists.")

    print("[PASS] Personalized baseline loaded.")

    print("[PASS] Corrected detector initialized.")

    print("[PASS] Observation window initialized.")

    print("[PASS] Deviation engine imported.")

    print("[PASS] Decision engine initialized.")

    print("[PASS] Continuous closure monitor initialized.")

    print("\nWebcam opened: No")

    print("Baseline modified: No")

    print("\nALL PREFLIGHT CHECKS PASSED")

    return baseline


# ==========================================================
# 12. LIVE MONITORING
# ==========================================================

def run_live(
    baseline,
    duration,
    camera_index
):

    LOGS.mkdir(
        parents=True,
        exist_ok=True
    )

    RESULTS.mkdir(
        parents=True,
        exist_ok=True
    )

    session_id = datetime.now().strftime(
        "%Y%m%d_%H%M%S_%f"
    )

    configuration = baseline[
        "configuration"
    ]

    baseline_path = Path(
        baseline["baseline_path"]
    )

    profile_path = (
        baseline_path.parent
        / "profile.json"
    )

    baseline_hash = file_hash(
        baseline_path
    )

    profile_hash = file_hash(
        profile_path
    )

    frame_path = (
        LOGS
        / f"live_monitoring_frames_{session_id}.csv"
    )

    event_path = (
        LOGS
        / f"live_monitoring_events_{session_id}.jsonl"
    )

    decision_path = (
        LOGS
        / f"live_monitoring_decisions_{session_id}.jsonl"
    )

    statistics_path = (
        RESULTS
        / f"live_monitoring_statistics_{session_id}.jsonl"
    )

    summary_path = (
        RESULTS
        / f"live_monitoring_summary_{session_id}.json"
    )

    detector = BlinkDetector(

        open_threshold=configuration[
            "open_threshold"
        ],

        closed_threshold=configuration[
            "closed_threshold"
        ],

        max_frame_gap=configuration[
            "max_frame_gap_seconds"
        ],

        max_transition_time=configuration[
            "max_transition_seconds"
        ]
    )

    window = ObservationWindow(

        duration=baseline[
            "reference_duration_seconds"
        ],

        max_frame_gap=configuration[
            "max_frame_gap_seconds"
        ],

        minimum_coverage=baseline["profile"][
            "minimum_time_coverage_percent"
        ]
    )

    decision_engine = DecisionEngine()

    closure_monitor = ContinuousClosureMonitor(

        closed_threshold=configuration[
            "closed_threshold"
        ],

        max_frame_gap=configuration[
            "max_frame_gap_seconds"
        ]
    )

    camera = cv2.VideoCapture(
        camera_index,
        cv2.CAP_DSHOW
    )

    landmarker = None

    total_frames = 0
    valid_frames = 0
    duplicate_frames = 0
    complete_events = 0
    statistical_updates = 0

    previous_hash = None

    previous_decision = None

    last_mp_timestamp = -1

    start_time = None

    elapsed = 0.0

    stop_reason = "NOT_STARTED"

    status_counts = {}

    window_result = {
        "status": "WINDOW_WARMING_UP",
        "features": {}
    }

    comparison = {
        "comparison_status": "WINDOW_WARMING_UP",
        "feature_results": {}
    }

    next_update = float(
        baseline["reference_duration_seconds"]
    )

    try:

        if not camera.isOpened():

            raise RuntimeError(
                "Unable to open webcam."
            )

        camera.set(
            cv2.CAP_PROP_FRAME_WIDTH,
            640
        )

        camera.set(
            cv2.CAP_PROP_FRAME_HEIGHT,
            480
        )

        camera.set(
            cv2.CAP_PROP_FPS,
            30
        )

        landmarker = create_landmarker()

        print("\nCamera backend:")

        print(camera.getBackendName())

        print("\nWarming up camera...")

        warmup_start = time.perf_counter()

        while (
            time.perf_counter() - warmup_start
            < 3.0
        ):

            camera.read()

        cv2.namedWindow(
            WINDOW_NAME,
            cv2.WINDOW_NORMAL
        )

        frame_fields = [

            "frame_number",

            "timestamp_seconds",

            "face_count",

            "valid_measurement",

            "duplicate_image",

            "right_ear",

            "left_ear",

            "average_ear",

            "eye_state",

            "closure_duration_seconds",

            "final_status",

            "decision_reason"
        ]

        with (

            open(
                frame_path,
                "w",
                newline="",
                encoding="utf-8"
            ) as frame_file,

            open(
                event_path,
                "w",
                encoding="utf-8"
            ) as event_file,

            open(
                decision_path,
                "w",
                encoding="utf-8"
            ) as decision_file,

            open(
                statistics_path,
                "w",
                encoding="utf-8"
            ) as statistics_file
        ):

            writer = csv.DictWriter(
                frame_file,
                fieldnames=frame_fields
            )

            writer.writeheader()

            start_time = time.perf_counter()

            print("\nLIVE MONITORING STARTED")

            print("Participant:", PARTICIPANT_ID)

            print("Session:", session_id)

            print("Press Q or ESC to stop.")

            while True:

                success, frame = camera.read()

                elapsed = (
                    time.perf_counter()
                    - start_time
                )

                if elapsed >= duration:

                    stop_reason = (
                        "TARGET_DURATION_REACHED"
                    )

                    break

                if not success:

                    stop_reason = (
                        "CAMERA_READ_FAILED"
                    )

                    break

                total_frames += 1

                raw_hash = hashlib.sha256(
                    frame.tobytes()
                ).digest()

                duplicate = (
                    previous_hash is not None
                    and raw_hash == previous_hash
                )

                previous_hash = raw_hash

                if duplicate:

                    duplicate_frames += 1

                rgb = cv2.cvtColor(
                    frame,
                    cv2.COLOR_BGR2RGB
                )

                mp_image = mp.Image(

                    image_format=(
                        mp.ImageFormat.SRGB
                    ),

                    data=rgb
                )

                mp_timestamp = max(

                    int(elapsed * 1000),

                    last_mp_timestamp + 1
                )

                last_mp_timestamp = (
                    mp_timestamp
                )

                result = (
                    landmarker.detect_for_video(
                        mp_image,
                        mp_timestamp
                    )
                )

                face_count = len(
                    result.face_landmarks
                )

                right_ear = None
                left_ear = None
                average_ear = None

                valid = False

                if (
                    face_count == 1
                    and not duplicate
                ):

                    landmarks = (
                        result.face_landmarks[0]
                    )

                    right_points = get_eye_points(
                        frame,
                        landmarks,
                        RIGHT_EYE
                    )

                    left_points = get_eye_points(
                        frame,
                        landmarks,
                        LEFT_EYE
                    )

                    right_ear = calculate_ear(
                        right_points
                    )

                    left_ear = calculate_ear(
                        left_points
                    )

                    if (
                        right_ear is not None
                        and left_ear is not None
                    ):

                        average_ear = (
                            right_ear + left_ear
                        ) / 2.0

                        valid = True

                        valid_frames += 1

                        draw_eye(
                            frame,
                            right_points
                        )

                        draw_eye(
                            frame,
                            left_points
                        )

                # ------------------------------------------
                # Corrected blink detector
                # ------------------------------------------

                event = detector.update(

                    average_ear if valid else None,

                    elapsed
                )

                window.add_frame(

                    timestamp=elapsed,

                    valid_measurement=valid,

                    state=detector.state
                )

                if event is not None:

                    window.add_event(event)

                    complete_events += 1

                    event_file.write(

                        json.dumps(
                            event,
                            allow_nan=False
                        ) + "\n"
                    )

                    event_file.flush()

                # ------------------------------------------
                # Independent closure monitoring
                # ------------------------------------------

                closure_result = (
                    closure_monitor.update(

                        timestamp=elapsed,

                        ear=average_ear,

                        valid_measurement=valid
                    )
                )

                # ------------------------------------------
                # Statistical observation update
                # ------------------------------------------

                if elapsed >= next_update:

                    window_result = (
                        window.calculate_features(
                            elapsed
                        )
                    )

                    if window_result["status"] == (
                        "FEATURES_AVAILABLE"
                    ):

                        observation = window_result[
                            "observation"
                        ]

                        comparison = compare_parameters(

                            current_features=(
                                window_result["features"]
                            ),

                            baseline=baseline,

                            observation_duration_seconds=(
                                observation[
                                    "window_duration_seconds"
                                ]
                            ),

                            valid_observation_seconds=(
                                observation[
                                    "valid_observation_seconds"
                                ]
                            ),

                            known_state_seconds=(
                                observation[
                                    "known_state_seconds"
                                ]
                            )
                        )

                    else:

                        comparison = {

                            "comparison_status": (
                                window_result["status"]
                            ),

                            "feature_results": {}
                        }

                    statistical_result = (
                        decision_engine.update_statistics(

                            comparison,

                            elapsed
                        )
                    )

                    statistical_updates += 1

                    statistics_file.write(

                        json.dumps({

                            "timestamp_seconds": elapsed,

                            "window_result": window_result,

                            "comparison": comparison,

                            "statistical_decision": (
                                statistical_result
                            )

                        }, allow_nan=False) + "\n"
                    )

                    statistics_file.flush()

                    print(

                        f"[STATISTICS] {elapsed:.1f}s | "

                        f"{comparison['comparison_status']} | "

                        f"{statistical_result['status']}"
                    )

                    # Schedule from actual update time
                    # to prevent artificial persistence.

                    next_update = (
                        elapsed + UPDATE_INTERVAL
                    )

                # ------------------------------------------
                # Final decision
                # ------------------------------------------

                decision = (
                    decision_engine.final_decision(

                        closure_result,

                        elapsed
                    )
                )

                status = decision["final_status"]

                status_counts[status] = (

                    status_counts.get(
                        status, 0
                    ) + 1
                )

                decision_key = (

                    status,

                    decision["reason"]
                )

                if decision_key != previous_decision:

                    print(

                        f"[DECISION] {elapsed:.2f}s | "

                        f"{status} | "

                        f"{decision['reason']}"
                    )

                    decision_file.write(

                        json.dumps({

                            "timestamp_seconds": elapsed,

                            **decision

                        }, allow_nan=False) + "\n"
                    )

                    decision_file.flush()

                    previous_decision = (
                        decision_key
                    )

                # ------------------------------------------
                # Save frame measurements
                # ------------------------------------------

                writer.writerow({

                    "frame_number": total_frames,

                    "timestamp_seconds": (
                        round(elapsed, 6)
                    ),

                    "face_count": face_count,

                    "valid_measurement": int(valid),

                    "duplicate_image": int(duplicate),

                    "right_ear": right_ear,

                    "left_ear": left_ear,

                    "average_ear": average_ear,

                    "eye_state": detector.state,

                    "closure_duration_seconds": (
                        decision[
                            "closure_duration_seconds"
                        ]
                    ),

                    "final_status": status,

                    "decision_reason": (
                        decision["reason"]
                    )
                })

                fps = (

                    total_frames / elapsed

                    if elapsed > 0

                    else 0.0
                )

                dashboard = build_dashboard(

                    frame,

                    elapsed,

                    fps,

                    average_ear,

                    detector.state,

                    face_count,

                    decision,

                    window_result,

                    comparison,

                    baseline
                )

                cv2.imshow(
                    WINDOW_NAME,
                    dashboard
                )

                key = cv2.waitKey(1) & 0xFF

                if key in [
                    ord("q"),
                    27
                ]:

                    stop_reason = "USER_STOPPED"

                    break

                if cv2.getWindowProperty(

                    WINDOW_NAME,

                    cv2.WND_PROP_VISIBLE

                ) < 1:

                    stop_reason = "WINDOW_CLOSED"

                    break

    except KeyboardInterrupt:

        stop_reason = "KEYBOARD_INTERRUPT"

    except Exception:

        stop_reason = "RUNTIME_ERROR"

        raise

    finally:

        if start_time is not None:

            elapsed = (
                time.perf_counter()
                - start_time
            )

        detector.reset(
            "SESSION_ENDED"
        )

        camera.release()

        if landmarker is not None:

            landmarker.close()

        cv2.destroyAllWindows()

        baseline_unchanged = (

            file_hash(baseline_path)
            == baseline_hash
        )

        profile_unchanged = (

            file_hash(profile_path)
            == profile_hash
        )

        summary = {

            "session_id": session_id,

            "participant_id": PARTICIPANT_ID,

            "recording_type": (
                "EXPERIMENTAL_LIVE_MONITORING"
            ),

            "duration_seconds": elapsed,

            "stop_reason": stop_reason,

            "total_frames": total_frames,

            "valid_frames": valid_frames,

            "duplicate_frames": duplicate_frames,

            "valid_frame_percentage": (

                valid_frames / total_frames * 100

                if total_frames > 0

                else 0
            ),

            "complete_events": complete_events,

            "rejected_events": detector.rejected_count,

            "statistical_updates": statistical_updates,

            "status_frame_counts": status_counts,

            "baseline_unchanged": baseline_unchanged,

            "profile_unchanged": profile_unchanged,

            "measurement_method": "MediaPipe EAR",

            "audible_alert_enabled": False,

            "clinical_validation": False,

            "driving_validation": False,

            "frame_file": str(frame_path),

            "event_file": str(event_path),

            "decision_file": str(decision_path),

            "statistics_file": str(statistics_path)
        }

        with open(

            summary_path,

            "w",

            encoding="utf-8"

        ) as file:

            json.dump(

                summary,

                file,

                indent=4,

                allow_nan=False
            )

        print("\n" + "=" * 65)

        print("LIVE MONITORING SESSION SUMMARY")

        print("=" * 65)

        print("Participant:", PARTICIPANT_ID)

        print("Stop reason:", stop_reason)

        print(f"Duration: {elapsed:.2f} seconds")

        print("Total frames:", total_frames)

        print("Valid frames:", valid_frames)

        print("Duplicate frames:", duplicate_frames)

        print("Complete events:", complete_events)

        print(
            "Rejected events:",
            detector.rejected_count
        )

        print(
            "Statistical updates:",
            statistical_updates
        )

        print("\nDecision frame counts:")

        for name, count in status_counts.items():

            print(f"  {name}: {count}")

        print(
            "\nBaseline unchanged:",
            baseline_unchanged
        )

        print(
            "Participant profile unchanged:",
            profile_unchanged
        )

        print("Audible alert enabled: No")

        print(
            "\nSummary saved:",
            summary_path
        )


# ==========================================================
# 13. MAIN PROGRAM
# ==========================================================

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(

        "--mode",

        choices=[
            "preflight",
            "live"
        ],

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

    if args.duration <= 0:

        raise ValueError(
            "Duration must be positive."
        )

    baseline = preflight()

    if args.mode == "preflight":

        return

    print("\nEXPERIMENTAL MONITORING ONLY")

    print("Do not use while driving.")

    confirmation = input(

        "Is participant P001 present and consenting? "
        "Type YES: "

    ).strip().upper()

    if confirmation != "YES":

        print("Monitoring cancelled.")

        return

    run_live(

        baseline,

        args.duration,

        args.camera
    )


if __name__ == "__main__":

    main()

#python -m py_compile src/43_realtime_personalized_monitoring.py
#python src/43_realtime_personalized_monitoring.py
#python src/43_realtime_personalized_monitoring.py --mode live --duration 60
#python src/43_realtime_personalized_monitoring.py --mode live --duration 330