import cv2
import mediapipe as mp
import numpy as np
import time
import json
import csv
import math
import hashlib
import importlib

from pathlib import Path
from datetime import datetime
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

from participant_manager import (
    select_participant,
    get_participant_paths
)


# ==========================================
# 1. CONFIGURATION
# ==========================================

PROJECT = Path(__file__).resolve().parent.parent

LANDMARKER_PATH = (
    PROJECT / "models" / "face_landmarker.task"
)

RIGHT_EYE = [33, 160, 158, 133, 153, 144]
LEFT_EYE = [362, 385, 387, 263, 373, 380]

MAX_FRAME_GAP = 0.20
MAX_TRANSITION_TIME = 0.50

EXPECTED_BLINKS = 10
EXPECTED_LONG_CLOSURES = 3

MINIMUM_COVERAGE = 90.0

DETECTOR_MODULE = importlib.import_module(
    "50_refined_blink_detector"
)

BlinkDetector = DETECTOR_MODULE.BlinkDetector

DETECTOR_VERSION = DETECTOR_MODULE.DETECTOR_VERSION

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
    "participant_id",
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
    "event_id"
]

COLORS = {
    "OPEN": (0, 255, 0),
    "CLOSING": (0, 165, 255),
    "CLOSED": (0, 0, 255),
    "REOPENING": (255, 200, 0),
    "UNKNOWN": (180, 180, 180)
}


# ==========================================
# 2. FILE INTEGRITY
# ==========================================

def file_hash(path):

    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest()


# ==========================================
# 3. LOAD PARTICIPANT CALIBRATION
# ==========================================

def prepare_participant():

    participant_id, profile = select_participant()

    paths = get_participant_paths(participant_id)

    participant_dir = paths["participant_dir"]
    profile_path = paths["profile_path"]
    calibration_dir = paths["calibration_dir"]

    expected_dir = (
        PROJECT / "baseline" / "profiles"
        / participant_id
    )

    if participant_dir.resolve() != expected_dir:
        raise ValueError("Invalid participant directory.")

    if profile_path.resolve() != (
        expected_dir / "profile.json"
    ):
        raise ValueError("Invalid profile path.")

    if calibration_dir.resolve() != (
        expected_dir / "calibration"
    ):
        raise ValueError("Invalid calibration directory.")

    if profile.get("consent_confirmed") is not True:
        raise ValueError("Participant consent required.")

    if profile.get("calibration_status") != "PROVISIONAL":
        raise ValueError(
            "Participant must have a provisional calibration."
        )

    if profile.get("baseline_status") != "PENDING":
        raise ValueError("Baseline status must be PENDING.")

    if profile.get("completed_sessions") != 0:
        raise ValueError("Baseline sessions already exist.")

    relative_path = profile.get("calibration_file")

    if not relative_path:
        raise ValueError("No calibration linked.")

    if Path(relative_path).is_absolute():
        raise ValueError("Absolute calibration path rejected.")

    calibration_path = (
        PROJECT / relative_path
    ).resolve()

    if calibration_path.parent != calibration_dir.resolve():
        raise ValueError(
            "Calibration is outside participant directory."
        )

    if not calibration_path.is_file():
        raise FileNotFoundError("Calibration file not found.")

    with calibration_path.open(
        encoding="utf-8"
    ) as file:

        calibration = json.load(file)

    if calibration.get("participant_id") != participant_id:
        raise ValueError("Calibration ownership mismatch.")

    calibration_session_id = calibration.get("session_id")

    if not calibration_session_id:
        raise ValueError("Missing calibration session ID.")

    if calibration_session_id != profile.get(
        "calibration_session_id"
    ):
        raise ValueError("Calibration session mismatch.")

    if calibration.get("validation_status") != "Provisional":
        raise ValueError("Unexpected calibration status.")

    if calibration.get("measurement_method") != "MediaPipe EAR":
        raise ValueError("Unexpected measurement method.")

    if calibration.get("calibration_version") != "3.0":
        raise ValueError("Unsupported calibration version.")

    open_threshold = float(
        calibration["open_threshold"]
    )

    closed_threshold = float(
        calibration["closed_threshold"]
    )

    if not all(
        math.isfinite(value)
        for value in [open_threshold, closed_threshold]
    ):
        raise ValueError("Non-finite EAR thresholds.")

    if not 0 <= closed_threshold < open_threshold:
        raise ValueError("Invalid EAR threshold ordering.")

    linked_thresholds = profile["calibration_thresholds"]

    for key in [
        "open_threshold",
        "closed_threshold",
        "open_ear_median",
        "closed_ear_median"
    ]:

        if not math.isclose(
            float(calibration[key]),
            float(linked_thresholds[key]),
            rel_tol=0,
            abs_tol=1e-8
        ):
            raise ValueError(
                f"Linked calibration mismatch: {key}"
            )

    for key in [
        "open_measurement_coverage",
        "closed_measurement_coverage"
    ]:

        if not 0.90 <= float(calibration[key]) <= 1.0:
            raise ValueError(
                "Insufficient calibration coverage."
            )

    if not LANDMARKER_PATH.is_file():
        raise FileNotFoundError(
            "Face Landmarker model not found."
        )

    print("\n--- Participant Calibration Loaded ---")

    print("Participant:", participant_id)
    print("Calibration session:", calibration_session_id)
    print("Calibration file:", calibration_path.name)

    print(f"Open threshold: {open_threshold:.6f}")
    print(f"Closed threshold: {closed_threshold:.6f}")

    print("Detector version:", DETECTOR_VERSION)

    print("Calibration ownership verified.")

    return {
        "participant_id": participant_id,
        "participant_dir": participant_dir,
        "profile_path": profile_path,
        "calibration_path": calibration_path,
        "calibration_session_id": calibration_session_id,
        "open_threshold": open_threshold,
        "closed_threshold": closed_threshold,
        "profile_hash": file_hash(profile_path),
        "calibration_hash": file_hash(calibration_path)
    }


# ==========================================
# 4. CONTROLLED TEST INSTRUCTIONS
# ==========================================

def confirm_recording(participant_id):

    print("\n" + "=" * 60)
    print("CONTROLLED CALIBRATION RECORDING")
    print("=" * 60)

    print("Participant:", participant_id)

    print("\nInstructions:")

    print("1. Sit comfortably in front of the webcam.")
    print("2. Keep only one person visible.")
    print("3. Begin with your eyes naturally open.")
    print("4. Perform 10 normal blinks.")
    print("5. Perform 3 separate long eye closures.")
    print("6. Keep each long closure around 2 seconds.")
    print("7. Reopen your eyes fully between events.")
    print("8. Press Q after completing the protocol.")
    print("9. Press ESC to abort the recording.")

    print("\nDo not perform this test while driving.")

    print(
        "Do not force yourself to suppress natural blinks."
    )

    print(
        "Stop immediately if you feel uncomfortable."
    )

    answer = input(
        "\nStart controlled recording? (y/n): "
    ).strip().lower()

    return answer == "y"


# ==========================================
# 5. CREATE SESSION DIRECTORY
# ==========================================

def create_session_directory(participant_dir):

    validation_dir = (
        participant_dir / "controlled_validation"
    )

    if validation_dir.resolve() != validation_dir:
        raise ValueError(
            "Unexpected validation directory path."
        )

    validation_dir.mkdir(exist_ok=True)

    session_id = datetime.now().strftime(
        "%Y%m%d_%H%M%S_%f"
    )

    session_dir = validation_dir / session_id

    session_dir.mkdir(exist_ok=False)

    return session_id, session_dir


# ==========================================
# 6. EXTRACT EYE LANDMARKS
# ==========================================

def get_eye_points(frame, landmarks, indices):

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
# 7. CALCULATE EAR
# ==========================================

def calculate_ear(points):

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
# 8. DISPLAY FUNCTION
# ==========================================

def display_text(frame, text, y, color):

    cv2.putText(
        frame,
        text,
        (15, y),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.60,
        color,
        2
    )


# ==========================================
# 9. MEDIAPIPE CONFIGURATION
# ==========================================

def create_landmarker_options():

    return vision.FaceLandmarkerOptions(

        base_options=python.BaseOptions(
            model_asset_path=str(LANDMARKER_PATH)
        ),

        running_mode=vision.RunningMode.VIDEO,

        num_faces=2,

        min_face_detection_confidence=0.5,
        min_face_presence_confidence=0.5,
        min_tracking_confidence=0.5
    )


# ==========================================
# 10. CONTROLLED WEBCAM RECORDING
# ==========================================

def record_session(context, session_id, session_dir):

    participant_id = context["participant_id"]

    event_path = session_dir / "blink_events.csv"

    frame_path = (
        session_dir / "synchronized_frames.csv"
    )

    metadata_path = (
        session_dir / "session_metadata.json"
    )

    detector = BlinkDetector(
        open_threshold=context["open_threshold"],
        closed_threshold=context["closed_threshold"],
        max_frame_gap=MAX_FRAME_GAP,
        max_transition_time=MAX_TRANSITION_TIME
    )

    options = create_landmarker_options()

    cap = cv2.VideoCapture(0)

    if not cap.isOpened():

        cap.release()

        raise RuntimeError("Unable to open webcam.")

    total_frames = 0
    valid_frames = 0

    previous_timestamp = -1

    events = []

    duration = 0.0
    start_time = None

    stop_reason = "UNEXPECTED_STOP"
    recording_error = None

    window_name = "Controlled Calibration Recording"

    try:

        with event_path.open(
            "x",
            encoding="utf-8",
            newline=""
        ) as event_file, frame_path.open(
            "x",
            encoding="utf-8",
            newline=""
        ) as frame_file:

            event_writer = csv.DictWriter(
                event_file,
                fieldnames=EVENT_FIELDS
            )

            frame_writer = csv.DictWriter(
                frame_file,
                fieldnames=FRAME_FIELDS
            )

            event_writer.writeheader()
            frame_writer.writeheader()

            with vision.FaceLandmarker.create_from_options(
                options
            ) as landmarker:

                cv2.namedWindow(window_name)

                start_time = time.perf_counter()

                print("\nControlled recording started.")

                while True:

                    ret, frame = cap.read()

                    if not ret:

                        stop_reason = "CAMERA_FAILURE"

                        break

                    total_frames += 1

                    elapsed = (
                        time.perf_counter() - start_time
                    )

                    timestamp_ms = max(
                        int(elapsed * 1000),
                        previous_timestamp + 1
                    )

                    previous_timestamp = timestamp_ms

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

                        status = "Multiple faces detected"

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

                        status = "Invalid eye measurement"

                        if (
                            right_ear is not None
                            and left_ear is not None
                        ):

                            average_ear = (
                                right_ear + left_ear
                            ) / 2.0

                            valid_frames += 1

                            status = "Eye tracking active"

                    previous_state = detector.state

                    event = detector.update(
                        average_ear,
                        elapsed
                    )

                    frame_writer.writerow({

                        "participant_id": participant_id,

                        "session_id": session_id,

                        "frame_number": total_frames,

                        "timestamp_seconds": round(
                            elapsed, 6
                        ),

                        "face_count": face_count,

                        "valid_measurement": int(
                            average_ear is not None
                        ),

                        "right_ear": right_ear,

                        "left_ear": left_ear,

                        "average_ear": average_ear,

                        "previous_state": previous_state,

                        "current_state": detector.state,

                        "state_changed": int(
                            previous_state != detector.state
                        ),

                        "status": status,

                        "event_id": (
                            event["event_id"]
                            if event else ""
                        )
                    })

                    if total_frames % 30 == 0:
                        frame_file.flush()

                    if event is not None:

                        events.append(event)

                        event_writer.writerow({

                            key: round(value, 6)
                            if isinstance(value, float)
                            else value

                            for key, value in event.items()
                        })

                        event_file.flush()
                        frame_file.flush()

                        print(
                            f"Event {event['event_id']}: "
                            f"Duration = "
                            f"{event['blink_duration']:.3f}s, "
                            f"Closed = "
                            f"{event['closed_eye_time']:.3f}s"
                        )

                    color = COLORS[detector.state]

                    if average_ear is not None:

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
                            f"EAR: {average_ear:.3f}",
                            95,
                            (0, 255, 255)
                        )

                    display_text(
                        frame,
                        f"Participant: {participant_id}",
                        30,
                        (255, 255, 255)
                    )

                    display_text(
                        frame,
                        status,
                        60,
                        (0, 255, 0)
                        if average_ear is not None
                        else (0, 0, 255)
                    )

                    display_text(
                        frame,
                        f"State: {detector.state}",
                        125,
                        color
                    )

                    display_text(
                        frame,
                        f"Complete events: "
                        f"{detector.blink_count}",
                        155,
                        (0, 255, 0)
                    )

                    display_text(
                        frame,
                        f"Rejected events: "
                        f"{detector.rejected_count}",
                        185,
                        (0, 165, 255)
                    )

                    display_text(
                        frame,
                        f"Recovered reopenings: "
                        f"{detector.recovered_reopenings}",
                        215,
                        (255, 255, 255)
                    )

                    display_text(
                        frame,
                        f"Time: {elapsed:.1f}s",
                        245,
                        (255, 255, 255)
                    )

                    display_text(
                        frame,
                        "Q: Finish | ESC: Abort",
                        frame.shape[0] - 15,
                        (255, 255, 255)
                    )

                    cv2.imshow(window_name, frame)

                    key = cv2.waitKey(1) & 0xFF

                    if key in (ord("q"), ord("Q")):

                        stop_reason = "USER_FINISHED"

                        break

                    if key == 27:

                        stop_reason = "USER_ABORTED"

                        break

                    try:

                        if cv2.getWindowProperty(
                            window_name,
                            cv2.WND_PROP_VISIBLE
                        ) < 1:

                            stop_reason = "WINDOW_CLOSED"

                            break

                    except cv2.error:

                        stop_reason = "WINDOW_ERROR"

                        break

    except KeyboardInterrupt:

        stop_reason = "KEYBOARD_INTERRUPT"

    except Exception as error:

        stop_reason = "RECORDING_ERROR"

        recording_error = str(error)

    finally:

        if start_time is not None:

            duration = (
                time.perf_counter() - start_time
            )

        detector.reset("SESSION_ENDED")

        cap.release()

        cv2.destroyAllWindows()

    # ======================================
    # 11. RECORDING COMPLETION CONFIRMATION
    # ======================================

    protocol_confirmed = False

    if stop_reason == "USER_FINISHED":

        try:

            answer = input(
                "\nDid you complete the planned "
                "10 blinks and 3 long closures? (y/n): "
            ).strip().lower()

            protocol_confirmed = answer == "y"

        except (KeyboardInterrupt, EOFError):

            protocol_confirmed = False

    coverage = (
        100 * valid_frames / total_frames
        if total_frames else 0.0
    )

    profile_unchanged = (
        file_hash(context["profile_path"])
        == context["profile_hash"]
    )

    calibration_unchanged = (
        file_hash(context["calibration_path"])
        == context["calibration_hash"]
    )

    recording_completed = (
        stop_reason == "USER_FINISHED"
        and protocol_confirmed
        and total_frames > 0
        and recording_error is None
        and profile_unchanged
        and calibration_unchanged
    )

    recording_status = (
        "COMPLETED"
        if recording_completed
        else "INCOMPLETE"
    )

    short_closures = sum(
        event["closed_eye_time"] < 0.5
        for event in events
    )

    extended_closures = sum(
        0.5 <= event["closed_eye_time"] < 1.0
        for event in events
    )

    long_closures = sum(
        event["closed_eye_time"] >= 1.0
        for event in events
    )

    # ======================================
    # 12. SAVE SESSION METADATA
    # ======================================

    metadata = {

        "participant_id": participant_id,

        "session_id": session_id,

        "session_type": "CONTROLLED_VALIDATION",

        "created_at": datetime.now().isoformat(),

        "recording_status": recording_status,

        "stop_reason": stop_reason,

        "recording_error": recording_error,

        "protocol_completion_confirmed":
            protocol_confirmed,

        "calibration_session_id":
            context["calibration_session_id"],

        "calibration_file":
            context["calibration_path"].name,

        "calibration_relative_path":
            context["calibration_path"]
            .relative_to(PROJECT).as_posix(),

        "calibration_sha256":
            context["calibration_hash"],

        "open_threshold":
            context["open_threshold"],

        "closed_threshold":
            context["closed_threshold"],

        "detector_version": DETECTOR_VERSION,

        "detector_source":
            "50_refined_blink_detector",

        "max_frame_gap_seconds":
            MAX_FRAME_GAP,

        "max_transition_seconds":
            MAX_TRANSITION_TIME,

        "expected_blinks": EXPECTED_BLINKS,

        "expected_long_closures":
            EXPECTED_LONG_CLOSURES,

        "event_file": event_path.name,

        "frame_file": frame_path.name,

        "total_frames": total_frames,

        "valid_frames": valid_frames,

        "complete_events": detector.blink_count,

        "rejected_events": detector.rejected_count,

        "rejection_reasons":
            dict(detector.rejection_reasons),

        "recovered_reopenings":
            detector.recovered_reopenings,

        "short_closure_candidates": short_closures,

        "extended_closures": extended_closures,

        "long_closures": long_closures,

        "duration_seconds": duration,

        "frame_coverage_percent": coverage,

        "minimum_coverage_percent":
            MINIMUM_COVERAGE,

        "minimum_frame_coverage_met":
            coverage >= MINIMUM_COVERAGE,

        "average_fps": (
            total_frames / duration
            if duration > 0 else 0.0
        ),

        "measurement_method": "MediaPipe EAR",

        "profile_unchanged": profile_unchanged,

        "calibration_unchanged":
            calibration_unchanged,

        "event_level_ground_truth_available": False,

        "validation_status": "PENDING",

        "baseline_eligible": False,

        "clinical_validation": False
    }

    with metadata_path.open(
        "x",
        encoding="utf-8"
    ) as file:

        json.dump(
            metadata,
            file,
            indent=4,
            allow_nan=False
        )

    # ======================================
    # 13. DISPLAY RECORDING SUMMARY
    # ======================================

    print("\n" + "=" * 60)

    print("CONTROLLED RECORDING SUMMARY")

    print("=" * 60)

    print("Participant:", participant_id)

    print("Session ID:", session_id)

    print("Recording status:", recording_status)

    print("Stop reason:", stop_reason)

    print("Protocol confirmed:", protocol_confirmed)

    print(f"Duration: {duration:.2f} seconds")

    print("Total frames:", total_frames)

    print("Valid frames:", valid_frames)

    print(f"Frame coverage: {coverage:.2f}%")

    print("Complete events:", detector.blink_count)

    print("Short closure candidates:", short_closures)

    print("Extended closures:", extended_closures)

    print("Long closures:", long_closures)

    print("Rejected events:", detector.rejected_count)

    print(
        "Recovered reopenings:",
        detector.recovered_reopenings
    )

    print(
        "Rejection reasons:",
        dict(detector.rejection_reasons)
    )

    print("Profile unchanged:", profile_unchanged)

    print(
        "Calibration unchanged:",
        calibration_unchanged
    )

    print("\nEvent CSV:")
    print(event_path)

    print("\nFrame CSV:")
    print(frame_path)

    print("\nSession metadata:")
    print(metadata_path)

    print("\nCalibration validation: PENDING")

    print("Baseline eligibility: False")

    print("Clinical validation: False")

    if recording_error:

        print("\nRecording error:", recording_error)

    print("=" * 60)

    if not recording_completed:

        print(
            "Recording incomplete. "
            "Do not use it as a completed validation session."
        )

    else:

        print(
            "Recording completed. "
            "Independent validation is still required."
        )


# ==========================================
# 14. MAIN PROGRAM
# ==========================================

def main():

    try:

        context = prepare_participant()

        if not confirm_recording(
            context["participant_id"]
        ):

            print("\nRecording cancelled.")

            print("Webcam was not opened.")

            return

        session_id, session_dir = (
            create_session_directory(
                context["participant_dir"]
            )
        )

        record_session(
            context,
            session_id,
            session_dir
        )

    except (
        ValueError,
        OSError,
        RuntimeError,
        KeyError,
        TypeError,
        cv2.error
    ) as error:

        print("\nERROR:", error)

        raise SystemExit(1)

    except KeyboardInterrupt:

        print("\nOperation cancelled.")

        raise SystemExit(1)


if __name__ == "__main__":

    main()

#python -m py_compile .\src\65_participant_controlled_recording.py