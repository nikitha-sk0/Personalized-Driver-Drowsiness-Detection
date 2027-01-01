
import argparse
import csv
import json
import time
import math
import hashlib
import importlib

from pathlib import Path
from datetime import datetime


# ==========================================
# 1. PROJECT CONFIGURATION
# ==========================================

PROJECT = Path(__file__).resolve().parent.parent

BASELINE = PROJECT / "baseline"
LOGS = PROJECT / "logs"
MODELS = PROJECT / "models"
RESULTS = PROJECT / "results"

PARTICIPANT_ID = "P001"

RIGHT_EYE = [33, 160, 158, 133, 153, 144]
LEFT_EYE = [362, 385, 387, 263, 373, 380]

MAX_FRAME_GAP = 0.20

LANDMARKER_FILE = MODELS / "face_landmarker.task"

PROFILE_FILE = (
    BASELINE / "profiles"
    / PARTICIPANT_ID / "profile.json"
)

EVENT_FIELDS = [
    "event_id",
    "start_time",
    "closed_start",
    "reopening_start",
    "end_time",
    "closing_time",
    "closed_eye_time",
    "reopening_time",
    "blink_duration"
]

FRAME_FIELDS = [
    "session_id",
    "frame_number",
    "timestamp_seconds",
    "face_count",
    "valid_measurement",
    "right_ear",
    "left_ear",
    "average_ear",
    "previous_state",
    "current_state",
    "state_changed",
    "status",
    "event_id",
    "duplicate_image",
    "rejection_reason"
]

REJECTION_FIELDS = [
    "frame_number",
    "timestamp_seconds",
    "reason",
    "count"
]


# ==========================================
# 2. IMPORT CORRECTED BLINK DETECTOR
# ==========================================

detector_module = importlib.import_module(
    "33_corrected_blink_detector"
)

BlinkDetector = detector_module.BlinkDetector


# ==========================================
# 3. LOAD PARTICIPANT PROFILE
# ==========================================

def load_configuration(configuration):

    if not PROFILE_FILE.exists():

        raise FileNotFoundError(
            f"Participant profile missing: {PROFILE_FILE}"
        )

    profile = json.loads(
        PROFILE_FILE.read_text(encoding="utf-8")
    )

    if profile["participant_id"] != PARTICIPANT_ID:

        raise ValueError("Participant ID mismatch.")

    if profile.get("consent_confirmed") is not True:

        raise ValueError("Consent not confirmed.")

    if (
        profile.get("calibration_status")
        != "CONTROLLED_TEST_PASSED"
    ):

        raise ValueError(
            "Controlled calibration test required."
        )

    calibration_id = profile["calibration_session_id"]

    calibration_file = (
        BASELINE
        / f"ear_calibration_{calibration_id}.json"
    )

    calibration = json.loads(
        calibration_file.read_text(encoding="utf-8")
    )

    if calibration["session_id"] != calibration_id:

        raise ValueError("Calibration ID mismatch.")

    linked = profile["calibration_thresholds"]

    original_open = float(
        calibration["open_threshold"]
    )

    original_closed = float(
        calibration["closed_threshold"]
    )

    if not math.isclose(
        original_open,
        float(linked["open_threshold"]),
        rel_tol=0,
        abs_tol=1e-8
    ):

        raise ValueError("Original open threshold mismatch.")

    if not math.isclose(
        original_closed,
        float(linked["closed_threshold"]),
        rel_tol=0,
        abs_tol=1e-8
    ):

        raise ValueError("Original closed threshold mismatch.")

    open_median = float(linked["open_ear_median"])

    closed_median = float(linked["closed_ear_median"])

    ear_range = open_median - closed_median

    if ear_range <= 0:

        raise ValueError("Invalid calibration range.")

    if configuration == "original":

        open_threshold = original_open
        closed_threshold = original_closed
        timeout = math.inf

    elif configuration == "moderate":

        open_threshold = (
            closed_median + 0.65 * ear_range
        )

        closed_threshold = (
            closed_median + 0.40 * ear_range
        )

        timeout = 0.50

    elif configuration == "higher":

        open_threshold = (
            closed_median + 0.65 * ear_range
        )

        closed_threshold = (
            closed_median + 0.50 * ear_range
        )

        timeout = 0.50

    else:

        raise ValueError("Unknown configuration.")

    if not 0 <= closed_threshold < open_threshold:

        raise ValueError("Invalid selected thresholds.")

    return {
        "profile": profile,
        "calibration_id": calibration_id,
        "calibration_file": calibration_file.name,
        "configuration": configuration,
        "original_open": original_open,
        "original_closed": original_closed,
        "open_threshold": open_threshold,
        "closed_threshold": closed_threshold,
        "timeout": timeout,
        "next_baseline_session": (
            int(profile["completed_sessions"]) + 1
        ),
        "required_sessions": int(
            profile["required_sessions"]
        ),
        "target_duration": int(
            profile["session_duration_seconds"]
        ),
        "minimum_coverage": float(
            profile["minimum_time_coverage_percent"]
        )
    }


# ==========================================
# 4. DISPLAY CONFIGURATION
# ==========================================

def print_configuration(config):

    print("\n--- Recording Configuration ---")

    print("Participant:", PARTICIPANT_ID)

    print(
        "Calibration session:",
        config["calibration_id"]
    )

    print(
        "Selected configuration:",
        config["configuration"]
    )

    print(
        "Original open threshold:",
        round(config["original_open"], 6)
    )

    print(
        "Original closed threshold:",
        round(config["original_closed"], 6)
    )

    print(
        "Active open threshold:",
        round(config["open_threshold"], 6)
    )

    print(
        "Active closed threshold:",
        round(config["closed_threshold"], 6)
    )

    print(
        "Transition timeout:",
        config["timeout"]
    )

    print(
        "Next baseline session:",
        config["next_baseline_session"]
    )

    print(
        "Required baseline sessions:",
        config["required_sessions"]
    )

    print(
        "Baseline target duration:",
        config["target_duration"]
    )

    print(
        "Minimum time coverage:",
        config["minimum_coverage"]
    )

    print("Camera backend: DirectShow")

    print("Original calibration modified: No")


# ==========================================
# 5. PREFLIGHT CHECK
# ==========================================

def preflight(config):

    print("\n--- PREFLIGHT CHECK ---")

    required_files = [
        PROFILE_FILE,
        LANDMARKER_FILE,
        BASELINE / config["calibration_file"],
        PROJECT / "src"
        / "33_corrected_blink_detector.py"
    ]

    for path in required_files:

        if not path.exists():

            raise FileNotFoundError(
                f"Missing required file: {path}"
            )

        print("PASS:", path.name)

    print("\n--- Detector Functional Tests ---")

    tests = detector_module.run_tests()

    for test in tests:

        status = (
            "PASS" if test["passed"] else "FAIL"
        )

        print(test["test"], ":", status)

    passed = sum(
        test["passed"] for test in tests
    )

    if passed != len(tests):

        raise RuntimeError(
            "Detector functional tests failed."
        )

    import cv2
    import mediapipe
    import numpy

    from mediapipe.tasks import python
    from mediapipe.tasks.python import vision

    print("\nOpenCV:", cv2.__version__)
    print("MediaPipe:", mediapipe.__version__)
    print("NumPy:", numpy.__version__)

    print(
        "Functional tests:",
        f"{passed}/{len(tests)}"
    )

    print("\nPREFLIGHT CHECK PASSED")

    print("Webcam opened: No")
    print("Participant data collected: No")
    print("Calibration modified: No")
    print("Baseline accepted: No")


# ==========================================
# 6. EYE LANDMARK EXTRACTION
# ==========================================

def get_eye_points(frame, landmarks, indices):

    import numpy as np

    height, width = frame.shape[:2]

    points = np.array([
        [
            landmarks[i].x * width,
            landmarks[i].y * height
        ]
        for i in indices
    ], dtype=np.float32)

    if not np.isfinite(points).all():

        return None

    if (
        np.any(points[:, 0] < 0)
        or np.any(points[:, 0] >= width)
        or np.any(points[:, 1] < 0)
        or np.any(points[:, 1] >= height)
    ):

        return None

    return points


# ==========================================
# 7. EAR CALCULATION
# ==========================================

def calculate_ear(points):

    import numpy as np

    if points is None:

        return None

    p1, p2, p3, p4, p5, p6 = points

    vertical_1 = np.linalg.norm(p2 - p6)

    vertical_2 = np.linalg.norm(p3 - p5)

    horizontal = np.linalg.norm(p1 - p4)

    if horizontal < 2:

        return None

    ear = float(
        (vertical_1 + vertical_2)
        / (2.0 * horizontal)
    )

    if not math.isfinite(ear):

        return None

    return ear


# ==========================================
# 8. DISPLAY HELPER
# ==========================================

def display_text(frame, text, y, color):

    import cv2

    cv2.putText(
        frame,
        text,
        (15, y),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        color,
        2
    )


# ==========================================
# 9. LIVE RECORDING
# ==========================================

def record(config, duration, camera_index):

    import cv2
    import mediapipe as mp
    import numpy as np

    from mediapipe.tasks import python
    from mediapipe.tasks.python import vision

    LOGS.mkdir(parents=True, exist_ok=True)

    RESULTS.mkdir(parents=True, exist_ok=True)

    session_id = datetime.now().strftime(
        "%Y%m%d_%H%M%S_%f"
    )

    event_file = (
        LOGS / f"blink_events_{session_id}.csv"
    )

    frame_file = (
        LOGS / f"synchronized_frames_{session_id}.csv"
    )

    rejection_file = (
        LOGS / f"rejected_events_{session_id}.csv"
    )

    metadata_file = (
        LOGS / f"synchronized_session_{session_id}.json"
    )

    detector = BlinkDetector(
        config["open_threshold"],
        config["closed_threshold"],
        max_frame_gap=MAX_FRAME_GAP,
        max_transition_time=config["timeout"]
    )

    options = vision.FaceLandmarkerOptions(

        base_options=python.BaseOptions(
            model_asset_path=str(LANDMARKER_FILE)
        ),

        running_mode=vision.RunningMode.VIDEO,

        num_faces=2,

        min_face_detection_confidence=0.5,

        min_face_presence_confidence=0.5,

        min_tracking_confidence=0.5
    )

    # DirectShow camera backend

    cap = cv2.VideoCapture(
        camera_index,
        cv2.CAP_DSHOW
    )

    if not cap.isOpened():

        cap.release()

        raise RuntimeError(
            "DirectShow webcam could not be opened."
        )

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    cap.set(cv2.CAP_PROP_FPS, 30)

    actual_backend = cap.getBackendName()

    actual_width = int(
        cap.get(cv2.CAP_PROP_FRAME_WIDTH)
    )

    actual_height = int(
        cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
    )

    reported_fps = float(
        cap.get(cv2.CAP_PROP_FPS)
    )

    total_frames = 0
    valid_frames = 0

    duplicate_pairs = 0
    comparable_pairs = 0

    changed_pairs = 0

    previous_hash = None

    previous_time = None
    previous_valid = False

    valid_observation_time = 0.0

    large_gaps = 0

    previous_timestamp_ms = -1

    events = []

    last_event = None

    stop_reason = "INTERRUPTED"

    start_time = None

    recording_duration = 0.0

    window_name = "Corrected Eye Recording"

    colors = {
        "UNKNOWN": (180, 180, 180),
        "OPEN": (0, 255, 0),
        "CLOSING": (0, 165, 255),
        "CLOSED": (0, 0, 255),
        "REOPENING": (255, 200, 0)
    }

    try:

        # Camera warm-up before recording

        print("\nWarming up webcam...")

        warmup_start = time.perf_counter()

        while (
            time.perf_counter() - warmup_start < 3
        ):

            ret, _ = cap.read()

            if not ret:

                raise RuntimeError(
                    "Camera warm-up failed."
                )

        with open(
            event_file,
            "w",
            newline="",
            encoding="utf-8"
        ) as event_handle, open(
            frame_file,
            "w",
            newline="",
            encoding="utf-8"
        ) as frame_handle, open(
            rejection_file,
            "w",
            newline="",
            encoding="utf-8"
        ) as rejection_handle:

            event_writer = csv.DictWriter(
                event_handle,
                fieldnames=EVENT_FIELDS
            )

            frame_writer = csv.DictWriter(
                frame_handle,
                fieldnames=FRAME_FIELDS
            )

            rejection_writer = csv.DictWriter(
                rejection_handle,
                fieldnames=REJECTION_FIELDS
            )

            event_writer.writeheader()

            frame_writer.writeheader()

            rejection_writer.writeheader()

            with vision.FaceLandmarker.create_from_options(
                options
            ) as landmarker:

                cv2.namedWindow(window_name)

                print("\nRecording started.")

                print("Participant:", PARTICIPANT_ID)

                print("Mode: EXPERIMENTAL VALIDATION")

                print("Target duration:", duration)

                print("Backend:", actual_backend)

                print("Press Q or ESC to stop.")

                start_time = time.perf_counter()

                try:

                    while True:

                        elapsed = (
                            time.perf_counter()
                            - start_time
                        )

                        if elapsed >= duration:

                            stop_reason = (
                                "TARGET_DURATION_REACHED"
                            )

                            break

                        ret, frame = cap.read()

                        elapsed = (
                            time.perf_counter()
                            - start_time
                        )

                        if not ret:

                            stop_reason = (
                                "CAMERA_READ_FAILED"
                            )

                            break

                        if elapsed >= duration:

                            stop_reason = (
                                "TARGET_DURATION_REACHED"
                            )

                            break

                        total_frames += 1

                        # --------------------------
                        # Camera freshness check
                        # --------------------------

                        current_hash = hashlib.sha256(
                            frame.tobytes()
                        ).digest()

                        duplicate = False

                        if previous_hash is not None:

                            comparable_pairs += 1

                            if current_hash == previous_hash:

                                duplicate = True

                                duplicate_pairs += 1

                            else:

                                changed_pairs += 1

                        previous_hash = current_hash

                        # --------------------------
                        # MediaPipe timestamp
                        # --------------------------

                        timestamp_ms = max(
                            int(elapsed * 1000),
                            previous_timestamp_ms + 1
                        )

                        previous_timestamp_ms = (
                            timestamp_ms
                        )

                        right_ear = None
                        left_ear = None
                        average_ear = None

                        right_points = None
                        left_points = None

                        status = "No face detected"

                        rgb = cv2.cvtColor(
                            frame,
                            cv2.COLOR_BGR2RGB
                        )

                        mp_image = mp.Image(
                            image_format=mp.ImageFormat.SRGB,
                            data=rgb
                        )

                        result = landmarker.detect_for_video(
                            mp_image,
                            timestamp_ms
                        )

                        face_count = len(
                            result.face_landmarks
                        )

                        if face_count > 1:

                            status = (
                                "Multiple faces detected"
                            )

                        elif face_count == 1:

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

                            status = (
                                "Invalid eye measurement"
                            )

                            if (
                                right_ear is not None
                                and left_ear is not None
                            ):

                                average_ear = (
                                    right_ear + left_ear
                                ) / 2.0

                                status = "Eye tracking active"

                        # --------------------------
                        # Measurement coverage
                        # --------------------------

                        valid = (
                            average_ear is not None
                        )

                        if valid:

                            valid_frames += 1

                        if previous_time is not None:

                            gap = elapsed - previous_time

                            if gap > MAX_FRAME_GAP:

                                large_gaps += 1

                            elif (
                                gap > 0
                                and valid
                                and previous_valid
                            ):

                                valid_observation_time += gap

                        previous_time = elapsed

                        previous_valid = valid

                        # --------------------------
                        # Corrected blink detection
                        # --------------------------

                        previous_state = detector.state

                        reasons_before = (
                            detector.rejection_reasons.copy()
                        )

                        event = detector.update(
                            average_ear,
                            elapsed
                        )

                        new_reasons = (
                            detector.rejection_reasons
                            - reasons_before
                        )

                        rejection_reason = "|".join(
                            new_reasons.keys()
                        )

                        for reason, count in new_reasons.items():

                            rejection_writer.writerow({
                                "frame_number": total_frames,
                                "timestamp_seconds": round(
                                    elapsed, 6
                                ),
                                "reason": reason,
                                "count": count
                            })

                        # --------------------------
                        # Save frame data
                        # --------------------------

                        frame_writer.writerow({
                            "session_id": session_id,
                            "frame_number": total_frames,
                            "timestamp_seconds": round(
                                elapsed, 6
                            ),
                            "face_count": face_count,
                            "valid_measurement": int(valid),
                            "right_ear": right_ear,
                            "left_ear": left_ear,
                            "average_ear": average_ear,
                            "previous_state": previous_state,
                            "current_state": detector.state,
                            "state_changed": int(
                                previous_state
                                != detector.state
                            ),
                            "status": status,
                            "event_id": (
                                event["event_id"]
                                if event else ""
                            ),
                            "duplicate_image": int(
                                duplicate
                            ),
                            "rejection_reason": (
                                rejection_reason
                            )
                        })

                        # --------------------------
                        # Save completed events
                        # --------------------------

                        if event is not None:

                            events.append(event)

                            last_event = event

                            event_writer.writerow({
                                key: round(value, 6)
                                if isinstance(value, float)
                                else value
                                for key, value
                                in event.items()
                            })

                            event_handle.flush()

                            print(
                                f"\nEvent {event['event_id']}"
                                f" | Duration: "
                                f"{event['blink_duration']:.3f}s"
                                f" | Closed: "
                                f"{event['closed_eye_time']:.3f}s"
                            )

                        if total_frames % 30 == 0:

                            frame_handle.flush()

                            rejection_handle.flush()

                        # --------------------------
                        # Display eye landmarks
                        # --------------------------

                        color = colors[detector.state]

                        if valid:

                            for points in [
                                right_points,
                                left_points
                            ]:

                                cv2.polylines(
                                    frame,
                                    [points.astype(np.int32)],
                                    True,
                                    color,
                                    2
                                )

                        display_text(
                            frame,
                            status,
                            25,
                            color
                        )

                        display_text(
                            frame,
                            f"Configuration: "
                            f"{config['configuration']}",
                            50,
                            (255, 255, 255)
                        )

                        display_text(
                            frame,
                            f"State: {detector.state}",
                            75,
                            color
                        )

                        if valid:

                            display_text(
                                frame,
                                f"EAR: {average_ear:.4f}",
                                100,
                                (0, 255, 255)
                            )

                        display_text(
                            frame,
                            f"Completed: "
                            f"{detector.blink_count}",
                            125,
                            (0, 255, 0)
                        )

                        display_text(
                            frame,
                            f"Rejected: "
                            f"{detector.rejected_count}",
                            150,
                            (0, 165, 255)
                        )

                        duplicate_percent = (
                            100 * duplicate_pairs
                            / max(comparable_pairs, 1)
                        )

                        display_text(
                            frame,
                            f"Duplicate images: "
                            f"{duplicate_percent:.1f}%",
                            175,
                            (255, 255, 255)
                        )

                        if last_event is not None:

                            display_text(
                                frame,
                                f"Last duration: "
                                f"{last_event['blink_duration']:.3f}s",
                                205,
                                (255, 255, 255)
                            )

                            display_text(
                                frame,
                                f"Closing: "
                                f"{last_event['closing_time']:.3f}s",
                                230,
                                (255, 255, 255)
                            )

                            display_text(
                                frame,
                                f"Closed: "
                                f"{last_event['closed_eye_time']:.3f}s",
                                255,
                                (255, 255, 255)
                            )

                            display_text(
                                frame,
                                f"Reopening: "
                                f"{last_event['reopening_time']:.3f}s",
                                280,
                                (255, 255, 255)
                            )

                        fps = total_frames / max(
                            elapsed, 0.001
                        )

                        display_text(
                            frame,
                            f"FPS: {fps:.1f}",
                            frame.shape[0] - 40,
                            (255, 255, 255)
                        )

                        display_text(
                            frame,
                            f"Time: {elapsed:.1f}/{duration}s",
                            frame.shape[0] - 15,
                            (255, 255, 255)
                        )

                        cv2.imshow(window_name, frame)

                        key = cv2.waitKey(1) & 0xFF

                        if key in (
                            ord("q"),
                            ord("Q"),
                            27
                        ):

                            stop_reason = "USER_STOPPED"

                            break

                        try:

                            visible = cv2.getWindowProperty(
                                window_name,
                                cv2.WND_PROP_VISIBLE
                            )

                            if visible < 1:

                                stop_reason = "WINDOW_CLOSED"

                                break

                        except cv2.error:

                            stop_reason = "WINDOW_CLOSED"

                            break

                except KeyboardInterrupt:

                    stop_reason = "KEYBOARD_INTERRUPT"

                except Exception:

                    stop_reason = "RECORDING_ERROR"

                    raise

                finally:

                    # Measure duration before cleanup

                    recording_duration = (
                        time.perf_counter()
                        - start_time
                    )

                    reasons_before = (
                        detector.rejection_reasons.copy()
                    )

                    detector.reset("SESSION_ENDED")

                    final_reasons = (
                        detector.rejection_reasons
                        - reasons_before
                    )

                    for reason, count in final_reasons.items():

                        rejection_writer.writerow({
                            "frame_number": total_frames,
                            "timestamp_seconds": round(
                                recording_duration, 6
                            ),
                            "reason": reason,
                            "count": count
                        })

    finally:

        cap.release()

        cv2.destroyAllWindows()

        if start_time is not None:

            # ------------------------------
            # Calculate recording quality
            # ------------------------------

            frame_coverage = (
                100 * valid_frames
                / max(total_frames, 1)
            )

            time_coverage = (
                100 * valid_observation_time
                / duration
            )

            duplicate_percent = (
                100 * duplicate_pairs
                / max(comparable_pairs, 1)
            )

            short_closures = sum(
                e["closed_eye_time"] < 0.5
                for e in events
            )

            extended_closures = sum(
                0.5 <= e["closed_eye_time"] < 1.0
                for e in events
            )

            prolonged_closures = sum(
                e["closed_eye_time"] >= 1.0
                for e in events
            )

            attempts = (
                detector.blink_count
                + detector.rejected_count
            )

            rejection_percent = (
                100 * detector.rejected_count / attempts
                if attempts else None
            )

            # ------------------------------
            # Save session metadata
            # ------------------------------

            metadata = {
                "session_id": session_id,
                "participant_id": PARTICIPANT_ID,
                "calibration_session_id": (
                    config["calibration_id"]
                ),
                "calibration_file": (
                    config["calibration_file"]
                ),
                "recording_type": (
                    "EXPERIMENTAL_VALIDATION"
                ),
                "baseline_session_number": None,
                "configuration": (
                    config["configuration"]
                ),
                "original_open_threshold": (
                    config["original_open"]
                ),
                "original_closed_threshold": (
                    config["original_closed"]
                ),
                "open_threshold": (
                    config["open_threshold"]
                ),
                "closed_threshold": (
                    config["closed_threshold"]
                ),
                "max_transition_seconds": (
                    config["timeout"]
                    if math.isfinite(config["timeout"])
                    else None
                ),
                "max_frame_gap_seconds": MAX_FRAME_GAP,
                "target_duration_seconds": duration,
                "duration_seconds": recording_duration,
                "stop_reason": stop_reason,
                "camera_backend": actual_backend,
                "camera_resolution": [
                    actual_width,
                    actual_height
                ],
                "camera_reported_fps": reported_fps,
                "average_processing_fps": (
                    total_frames
                    / max(recording_duration, 0.001)
                ),
                "total_frames": total_frames,
                "valid_frames": valid_frames,
                "frame_coverage_percent": frame_coverage,
                "valid_observation_seconds": (
                    valid_observation_time
                ),
                "time_coverage_percent": time_coverage,
                "minimum_time_coverage_percent": (
                    config["minimum_coverage"]
                ),
                "large_frame_gaps": large_gaps,
                "comparable_image_pairs": comparable_pairs,
                "duplicate_image_pairs": duplicate_pairs,
                "changed_image_pairs": changed_pairs,
                "duplicate_image_percent": duplicate_percent,
                "complete_events": detector.blink_count,
                "rejected_events": detector.rejected_count,
                "rejection_percent": rejection_percent,
                "rejection_reasons": dict(
                    detector.rejection_reasons
                ),
                "short_closure_candidates": short_closures,
                "extended_closures": extended_closures,
                "prolonged_closures": prolonged_closures,
                "event_file": event_file.name,
                "frame_file": frame_file.name,
                "rejection_file": rejection_file.name,
                "measurement_method": (
                    "MediaPipe EAR"
                ),
                "detector_version": (
                    "33_corrected_blink_detector"
                ),
                "quality_verification_status": "PENDING",
                "baseline_eligible": False,
                "baseline_accepted": False,
                "calibration_modified": False,
                "clinical_validation": False
            }

            metadata_file.write_text(
                json.dumps(metadata, indent=2),
                encoding="utf-8"
            )

            print("\n--- RECORDING SUMMARY ---")

            print(json.dumps(metadata, indent=2))

            print("\nMetadata saved:")

            print(metadata_file)

            print("\nWebcam closed successfully.")

            print("Baseline accepted: No")


# ==========================================
# 10. MAIN PROGRAM
# ==========================================

def main():

    parser = argparse.ArgumentParser(
        description=(
            "Corrected personalized eye recording"
        )
    )

    parser.add_argument(
        "--mode",
        choices=["preflight", "validation"],
        default="preflight"
    )

    parser.add_argument(
        "--configuration",
        choices=["original", "moderate", "higher"],
        default="moderate"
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

    config = load_configuration(
        args.configuration
    )

    print_configuration(config)

    if args.mode == "preflight":

        preflight(config)

        return

    if args.duration <= 0:

        raise ValueError(
            "Recording duration must be positive."
        )

    print("\nExperimental validation only.")

    print("Do not use while driving.")

    confirmation = input(
        "Is the calibrated participant P001 present "
        "and willing to participate? Type YES: "
    )

    if confirmation.strip() != "YES":

        print("Recording cancelled.")

        return

    record(
        config,
        args.duration,
        args.camera
    )


if __name__ == "__main__":

    main()
#python -m py_compile src/34_corrected_baseline_recording.py
#python src/34_corrected_baseline_recording.py
#python src/34_corrected_baseline_recording.py --mode validation --configuration moderate --duration 60
#python src/34_corrected_baseline_recording.py --mode validation --configuration higher --duration 300