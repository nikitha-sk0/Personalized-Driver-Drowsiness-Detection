
import cv2
import mediapipe as mp
import numpy as np
import time
import json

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

RIGHT_EYE = [33, 160, 158, 133, 153, 144]
LEFT_EYE = [362, 385, 387, 263, 373, 380]

PREPARE_TIME = 5
OPEN_TIME = 10
TRANSITION_TIME = 3
CLOSED_TIME = 5

TOTAL_TIME = (
    PREPARE_TIME
    + OPEN_TIME
    + TRANSITION_TIME
    + CLOSED_TIME
)

MINIMUM_COVERAGE = 0.90
MINIMUM_SAMPLES = 30

PROJECT = Path(__file__).resolve().parent.parent

LANDMARKER_PATH = (
    PROJECT / "models" / "face_landmarker.task"
)


# ==========================================
# 2. PARTICIPANT SELECTION
# ==========================================

def prepare_participant():

    participant_id, profile = select_participant()

    paths = get_participant_paths(participant_id)

    if profile.get("calibration_status") != "PENDING":
        raise ValueError(
            "Participant already has calibration information."
        )

    if profile.get("calibration_file") is not None:
        raise ValueError(
            "A calibration file is already linked."
        )

    if profile.get("completed_sessions") != 0:
        raise ValueError(
            "Participant already has baseline sessions."
        )

    if profile.get("baseline_status") != "PENDING":
        raise ValueError(
            "Participant already has baseline information."
        )

    if profile.get("baseline_file") is not None:
        raise ValueError(
            "A baseline file is already linked."
        )

    # Verify participant-specific directory paths

    expected_profiles = (
        PROJECT / "baseline" / "profiles"
    )

    expected_participant = (
        expected_profiles / participant_id
    )

    expected_calibration = (
        expected_participant / "calibration"
    )

    if expected_profiles.resolve() != expected_profiles:
        raise ValueError("Unsafe profiles directory.")

    if (
        paths["participant_dir"].resolve()
        != expected_participant
    ):
        raise ValueError("Unsafe participant directory.")

    if (
        paths["profile_path"].resolve()
        != expected_participant / "profile.json"
    ):
        raise ValueError("Unsafe participant profile path.")

    if (
        paths["calibration_dir"].resolve()
        != expected_calibration
    ):
        raise ValueError("Unsafe calibration directory.")

    if not expected_calibration.is_dir():
        raise FileNotFoundError(
            "Participant calibration directory not found."
        )

    if not LANDMARKER_PATH.is_file():
        raise FileNotFoundError(
            f"Face Landmarker model not found: "
            f"{LANDMARKER_PATH}"
        )

    print("\n--- Participant Calibration ---")
    print("Selected participant:", participant_id)
    print("Consent confirmed: Yes")
    print("Calibration status: PENDING")
    print("Calibration directory:")
    print(expected_calibration)

    confirmation = input(
        f"\nIs participant {participant_id} present "
        "and willing to begin calibration? (y/n): "
    ).strip().lower()

    if confirmation != "y":
        raise ValueError("Calibration cancelled.")

    return participant_id, expected_calibration


# ==========================================
# 3. GET EYE LANDMARKS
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
# 4. CALCULATE EAR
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

    if not np.isfinite(ear):
        return None

    return ear


# ==========================================
# 5. DISPLAY FUNCTION
# ==========================================

def display_text(frame, text, y, color):

    cv2.putText(
        frame,
        text,
        (15, y),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        color,
        2
    )


# ==========================================
# 6. MEDIAPIPE CONFIGURATION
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
# 7. COLLECT CALIBRATION SAMPLES
# ==========================================

def collect_calibration_samples(participant_id):

    open_samples = []
    closed_samples = []

    open_total_frames = 0
    closed_total_frames = 0

    previous_timestamp = -1
    completed = False

    window_name = (
        f"Personalized EAR Calibration - "
        f"{participant_id}"
    )

    options = create_landmarker_options()

    cap = cv2.VideoCapture(0)

    if not cap.isOpened():

        cap.release()

        raise RuntimeError(
            "Unable to open webcam."
        )

    print("\nEAR calibration starting...")
    print("Participant:", participant_id)
    print("Only one person should be visible.")
    print("Follow the instructions on the screen.")
    print("Press Q or ESC to cancel.")

    try:

        with vision.FaceLandmarker.create_from_options(
            options
        ) as landmarker:

            cv2.namedWindow(window_name)

            start_time = time.perf_counter()

            while True:

                ret, frame = cap.read()

                if not ret:

                    print("Frame capture failed.")
                    break

                elapsed = (
                    time.perf_counter() - start_time
                )

                timestamp_ms = max(
                    int(elapsed * 1000),
                    previous_timestamp + 1
                )

                previous_timestamp = timestamp_ms

                # ------------------------------
                # CALIBRATION PHASES
                # ------------------------------

                if elapsed < PREPARE_TIME:

                    phase = "PREPARE"

                    instruction = (
                        "Look directly at the camera"
                    )

                    remaining = (
                        PREPARE_TIME - elapsed
                    )

                elif elapsed < PREPARE_TIME + OPEN_TIME:

                    phase = "OPEN"

                    instruction = (
                        "Keep eyes normally OPEN"
                    )

                    remaining = (
                        PREPARE_TIME
                        + OPEN_TIME
                        - elapsed
                    )

                    open_total_frames += 1

                elif elapsed < (
                    PREPARE_TIME
                    + OPEN_TIME
                    + TRANSITION_TIME
                ):

                    phase = "TRANSITION"

                    instruction = (
                        "Prepare to close your eyes"
                    )

                    remaining = (
                        PREPARE_TIME
                        + OPEN_TIME
                        + TRANSITION_TIME
                        - elapsed
                    )

                elif elapsed < TOTAL_TIME:

                    phase = "CLOSED"

                    instruction = (
                        "Keep both eyes CLOSED"
                    )

                    remaining = (
                        TOTAL_TIME - elapsed
                    )

                    closed_total_frames += 1

                else:

                    completed = True
                    break

                # ------------------------------
                # MEDIAPIPE FACE DETECTION
                # ------------------------------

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

                status = "No face detected"

                status_color = (0, 0, 255)

                if len(result.face_landmarks) > 1:

                    status = (
                        "Multiple faces - sample rejected"
                    )

                elif len(result.face_landmarks) == 1:

                    landmarks = result.face_landmarks[0]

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

                        if phase == "OPEN":

                            open_samples.append(
                                average_ear
                            )

                        elif phase == "CLOSED":

                            closed_samples.append(
                                average_ear
                            )

                        for points in [
                            right_points,
                            left_points
                        ]:

                            cv2.polylines(
                                frame,
                                [points.astype(np.int32)],
                                True,
                                (0, 255, 0),
                                2
                            )

                        display_text(
                            frame,
                            f"Average EAR: "
                            f"{average_ear:.3f}",
                            180,
                            (255, 255, 0)
                        )

                        status = (
                            "Valid eye measurement"
                        )

                        status_color = (0, 255, 0)

                # ------------------------------
                # DISPLAY INFORMATION
                # ------------------------------

                display_text(
                    frame,
                    f"Participant: {participant_id}",
                    30,
                    (255, 255, 255)
                )

                display_text(
                    frame,
                    f"Phase: {phase}",
                    60,
                    (0, 255, 255)
                )

                display_text(
                    frame,
                    instruction,
                    90,
                    (0, 255, 255)
                )

                display_text(
                    frame,
                    f"Remaining: {remaining:.1f} seconds",
                    120,
                    (255, 255, 255)
                )

                display_text(
                    frame,
                    status,
                    150,
                    status_color
                )

                display_text(
                    frame,
                    f"Open samples: {len(open_samples)}",
                    210,
                    (0, 255, 0)
                )

                display_text(
                    frame,
                    f"Closed samples: "
                    f"{len(closed_samples)}",
                    240,
                    (0, 165, 255)
                )

                cv2.imshow(
                    window_name,
                    frame
                )

                key = cv2.waitKey(1) & 0xFF

                if key in (
                    ord("q"),
                    ord("Q"),
                    27
                ):
                    break

                try:

                    if cv2.getWindowProperty(
                        window_name,
                        cv2.WND_PROP_VISIBLE
                    ) < 1:
                        break

                except cv2.error:
                    break

    except KeyboardInterrupt:

        print("\nCalibration interrupted.")

    finally:

        cap.release()
        cv2.destroyAllWindows()

    if not completed:

        raise RuntimeError(
            "Calibration incomplete. "
            "Please run the program again."
        )

    return (
        open_samples,
        closed_samples,
        open_total_frames,
        closed_total_frames
    )


# ==========================================
# 8. VERIFY COLLECTED SAMPLES
# ==========================================

def verify_samples(
    open_samples,
    closed_samples,
    open_total_frames,
    closed_total_frames
):

    open_coverage = (
        len(open_samples)
        / max(open_total_frames, 1)
    )

    closed_coverage = (
        len(closed_samples)
        / max(closed_total_frames, 1)
    )

    print("\n--- Calibration Quality Check ---")

    print(
        "Open-eye samples:",
        len(open_samples)
    )

    print(
        "Closed-eye samples:",
        len(closed_samples)
    )

    print(
        f"Open coverage: "
        f"{open_coverage * 100:.2f}%"
    )

    print(
        f"Closed coverage: "
        f"{closed_coverage * 100:.2f}%"
    )

    if (
        len(open_samples) < MINIMUM_SAMPLES
        or len(closed_samples) < MINIMUM_SAMPLES
        or open_coverage < MINIMUM_COVERAGE
        or closed_coverage < MINIMUM_COVERAGE
    ):

        raise ValueError(
            "Insufficient valid calibration data. "
            "Improve lighting and face positioning "
            "and repeat calibration."
        )

    print("Calibration quality check passed.")

    return open_coverage, closed_coverage


# ==========================================
# 9. CALCULATE PERSONALIZED THRESHOLDS
# ==========================================

def calculate_thresholds(
    open_samples,
    closed_samples
):

    open_ear = float(
        np.median(open_samples)
    )

    closed_ear = float(
        np.median(closed_samples)
    )

    ear_range = open_ear - closed_ear

    open_lower = float(
        np.percentile(open_samples, 25)
    )

    closed_upper = float(
        np.percentile(closed_samples, 75)
    )

    if (
        ear_range < 0.05
        or open_lower <= closed_upper
    ):

        print("\nOpen EAR:", open_ear)
        print("Closed EAR:", closed_ear)

        raise ValueError(
            "Open and closed EAR values overlap "
            "or have insufficient separation."
        )

    closed_threshold = (
        closed_ear + 0.20 * ear_range
    )

    open_threshold = (
        closed_ear + 0.80 * ear_range
    )

    values = [
        closed_ear,
        closed_threshold,
        open_threshold,
        open_ear
    ]

    if not all(
        np.isfinite(value)
        for value in values
    ):

        raise ValueError(
            "Invalid EAR threshold values."
        )

    if not (
        0 <= closed_ear
        < closed_threshold
        < open_threshold
        < open_ear
    ):

        raise ValueError(
            "Invalid EAR threshold ordering."
        )

    return {
        "open_ear_median": open_ear,
        "closed_ear_median": closed_ear,
        "ear_range": ear_range,
        "closed_threshold": closed_threshold,
        "open_threshold": open_threshold
    }


# ==========================================
# 10. SAVE PARTICIPANT CALIBRATION
# ==========================================

def save_calibration(
    participant_id,
    calibration_dir,
    session_id,
    open_samples,
    closed_samples,
    open_coverage,
    closed_coverage,
    thresholds
):

    calibration_path = (
        calibration_dir
        / f"ear_calibration_{participant_id}_{session_id}.json"
    )

    if calibration_path.resolve() != calibration_path:

        raise ValueError(
            "Unsafe calibration output path."
        )

    calibration_data = {

        "participant_id": participant_id,

        "session_id": session_id,

        "created_at": datetime.now().isoformat(),

        "calibration_version": "3.0",

        "open_ear_median":
            thresholds["open_ear_median"],

        "closed_ear_median":
            thresholds["closed_ear_median"],

        "ear_range":
            thresholds["ear_range"],

        "closed_threshold":
            thresholds["closed_threshold"],

        "open_threshold":
            thresholds["open_threshold"],

        "open_sample_count":
            len(open_samples),

        "closed_sample_count":
            len(closed_samples),

        "open_measurement_coverage":
            open_coverage,

        "closed_measurement_coverage":
            closed_coverage,

        "minimum_required_coverage":
            MINIMUM_COVERAGE,

        "open_samples":
            open_samples,

        "closed_samples":
            closed_samples,

        "method":
            "Median-based EAR calibration",

        "measurement_method":
            "MediaPipe EAR",

        "validation_status":
            "Provisional",

        "clinical_validation":
            False
    }

    # Exclusive creation prevents overwriting
    # an existing calibration file.

    with open(
        calibration_path,
        "x",
        encoding="utf-8"
    ) as file:

        json.dump(
            calibration_data,
            file,
            indent=4,
            allow_nan=False
        )

    return calibration_path


# ==========================================
# 11. DISPLAY FINAL SUMMARY
# ==========================================

def display_summary(
    participant_id,
    session_id,
    calibration_path,
    thresholds,
    open_samples,
    closed_samples,
    open_coverage,
    closed_coverage
):

    print("\n" + "=" * 55)

    print("PARTICIPANT-SPECIFIC EAR CALIBRATION")

    print("=" * 55)

    print("Participant ID:", participant_id)

    print("Session ID:", session_id)

    print(
        "Open-eye samples:",
        len(open_samples)
    )

    print(
        "Closed-eye samples:",
        len(closed_samples)
    )

    print(
        f"Open-eye median EAR: "
        f"{thresholds['open_ear_median']:.4f}"
    )

    print(
        f"Closed-eye median EAR: "
        f"{thresholds['closed_ear_median']:.4f}"
    )

    print(
        f"EAR range: "
        f"{thresholds['ear_range']:.4f}"
    )

    print(
        f"Closed threshold: "
        f"{thresholds['closed_threshold']:.4f}"
    )

    print(
        f"Open threshold: "
        f"{thresholds['open_threshold']:.4f}"
    )

    print(
        f"Open coverage: "
        f"{open_coverage * 100:.2f}%"
    )

    print(
        f"Closed coverage: "
        f"{closed_coverage * 100:.2f}%"
    )

    print("\nCalibration file saved successfully!")

    print("Saved location:")

    print(calibration_path)

    print("\nValidation status: Provisional")

    print("Calibration linking is still required.")

    print("Independent threshold validation is required.")

    print("=" * 55)


# ==========================================
# 12. MAIN PROGRAM
# ==========================================

def main():

    try:

        participant_id, calibration_dir = (
            prepare_participant()
        )

        session_id = datetime.now().strftime(
            "%Y%m%d_%H%M%S_%f"
        )

        (
            open_samples,
            closed_samples,
            open_total_frames,
            closed_total_frames
        ) = collect_calibration_samples(
            participant_id
        )

        open_coverage, closed_coverage = (
            verify_samples(
                open_samples,
                closed_samples,
                open_total_frames,
                closed_total_frames
            )
        )

        thresholds = calculate_thresholds(
            open_samples,
            closed_samples
        )

        calibration_path = save_calibration(
            participant_id,
            calibration_dir,
            session_id,
            open_samples,
            closed_samples,
            open_coverage,
            closed_coverage,
            thresholds
        )

        display_summary(
            participant_id,
            session_id,
            calibration_path,
            thresholds,
            open_samples,
            closed_samples,
            open_coverage,
            closed_coverage
        )

    except (
        ValueError,
        OSError,
        RuntimeError
    ) as error:

        print("\nCalibration failed.")

        print("Reason:", error)

        raise SystemExit(1)

    except KeyboardInterrupt:

        print("\nCalibration cancelled.")

        raise SystemExit(1)


if __name__ == "__main__":

    main()


# Execution command:
# python src/63_participant_ear_calibration.py
