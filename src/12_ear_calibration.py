
import cv2
import mediapipe as mp
import numpy as np
import time
import json

from pathlib import Path
from datetime import datetime
from mediapipe.tasks import python
from mediapipe.tasks.python import vision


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

project_path = Path(__file__).resolve().parent.parent

landmarker_path = (
    project_path / "models" / "face_landmarker.task"
)

baseline_path = project_path / "baseline"
baseline_path.mkdir(parents=True, exist_ok=True)

session_id = datetime.now().strftime(
    "%Y%m%d_%H%M%S_%f"
)

profile_path = (
    baseline_path / f"ear_calibration_{session_id}.json"
)

if not landmarker_path.is_file():
    raise FileNotFoundError(landmarker_path)


# ==========================================
# 2. GET EYE LANDMARKS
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
# 3. CALCULATE EAR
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

    return float(
        (vertical_1 + vertical_2)
        / (2.0 * horizontal)
    )


# ==========================================
# 4. DISPLAY FUNCTION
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
# 5. MEDIAPIPE CONFIGURATION
# ==========================================

options = vision.FaceLandmarkerOptions(

    base_options=python.BaseOptions(
        model_asset_path=str(landmarker_path)
    ),

    running_mode=vision.RunningMode.VIDEO,

    num_faces=2,

    min_face_detection_confidence=0.5,
    min_face_presence_confidence=0.5,
    min_tracking_confidence=0.5
)


# ==========================================
# 6. STORAGE VARIABLES
# ==========================================

open_samples = []
closed_samples = []

open_total_frames = 0
closed_total_frames = 0

previous_timestamp = -1
completed = False

window_name = "Personalized EAR Calibration"


# ==========================================
# 7. START WEBCAM
# ==========================================

cap = cv2.VideoCapture(0)

if not cap.isOpened():
    cap.release()
    raise RuntimeError("Unable to open webcam.")

print("EAR calibration starting...")
print("Only one person should be visible.")
print("Follow the instructions on the screen.")


# ==========================================
# 8. CALIBRATION PROCESS
# ==========================================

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

            elapsed = time.perf_counter() - start_time

            timestamp_ms = max(
                int(elapsed * 1000),
                previous_timestamp + 1
            )

            previous_timestamp = timestamp_ms

            if elapsed < PREPARE_TIME:

                phase = "PREPARE"
                instruction = "Look directly at the camera"
                remaining = PREPARE_TIME - elapsed

            elif elapsed < PREPARE_TIME + OPEN_TIME:

                phase = "OPEN"
                instruction = "Keep eyes normally OPEN"

                remaining = (
                    PREPARE_TIME + OPEN_TIME - elapsed
                )

                open_total_frames += 1

            elif elapsed < (
                PREPARE_TIME
                + OPEN_TIME
                + TRANSITION_TIME
            ):

                phase = "TRANSITION"
                instruction = "Prepare to close your eyes"

                remaining = (
                    PREPARE_TIME
                    + OPEN_TIME
                    + TRANSITION_TIME
                    - elapsed
                )

            elif elapsed < TOTAL_TIME:

                phase = "CLOSED"
                instruction = "Keep both eyes CLOSED"
                remaining = TOTAL_TIME - elapsed

                closed_total_frames += 1

            else:

                completed = True
                break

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

                status = "Multiple faces - sample rejected"

            elif len(result.face_landmarks) == 1:

                landmarks = result.face_landmarks[0]

                right_points = get_eye_points(
                    frame, landmarks, RIGHT_EYE
                )

                left_points = get_eye_points(
                    frame, landmarks, LEFT_EYE
                )

                right_ear = calculate_ear(right_points)
                left_ear = calculate_ear(left_points)

                status = "Invalid eye measurement"

                if (
                    right_ear is not None
                    and left_ear is not None
                ):

                    average_ear = (
                        right_ear + left_ear
                    ) / 2.0

                    if phase == "OPEN":
                        open_samples.append(average_ear)

                    elif phase == "CLOSED":
                        closed_samples.append(average_ear)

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
                        f"Average EAR: {average_ear:.3f}",
                        150,
                        (255, 255, 0)
                    )

                    status = "Valid eye measurement"
                    status_color = (0, 255, 0)

            display_text(
                frame,
                f"Phase: {phase}",
                30,
                (0, 255, 255)
            )

            display_text(
                frame,
                instruction,
                60,
                (0, 255, 255)
            )

            display_text(
                frame,
                f"Remaining: {remaining:.1f} seconds",
                90,
                (255, 255, 255)
            )

            display_text(
                frame,
                status,
                120,
                status_color
            )

            display_text(
                frame,
                f"Open samples: {len(open_samples)}",
                180,
                (0, 255, 0)
            )

            display_text(
                frame,
                f"Closed samples: {len(closed_samples)}",
                210,
                (0, 165, 255)
            )

            cv2.imshow(window_name, frame)

            key = cv2.waitKey(1) & 0xFF

            if key in (ord("q"), ord("Q"), 27):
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

    print("Calibration interrupted.")

finally:

    cap.release()
    cv2.destroyAllWindows()


# ==========================================
# 9. VERIFY COLLECTED SAMPLES
# ==========================================

if not completed:

    print("Calibration incomplete.")
    print("Please run the program again.")
    raise SystemExit(1)

open_coverage = (
    len(open_samples) / max(open_total_frames, 1)
)

closed_coverage = (
    len(closed_samples) / max(closed_total_frames, 1)
)

if (
    len(open_samples) < 30
    or len(closed_samples) < 30
    or open_coverage < 0.80
    or closed_coverage < 0.80
):

    print("Insufficient valid calibration data.")
    print("Improve lighting and face positioning.")
    print("Please repeat calibration.")
    raise SystemExit(1)


# ==========================================
# 10. CALCULATE PERSONALIZED THRESHOLDS
# ==========================================

open_ear = float(np.median(open_samples))
closed_ear = float(np.median(closed_samples))

ear_range = open_ear - closed_ear

open_lower = float(np.percentile(open_samples, 25))
closed_upper = float(np.percentile(closed_samples, 75))

if ear_range < 0.05 or open_lower <= closed_upper:

    print("Calibration failed.")
    print("Open and closed EAR values overlap")
    print("or have insufficient separation.")
    print("Open EAR:", open_ear)
    print("Closed EAR:", closed_ear)
    print("Please repeat calibration.")

    raise SystemExit(1)

closed_threshold = closed_ear + 0.20 * ear_range

open_threshold = closed_ear + 0.80 * ear_range


# ==========================================
# 11. SAVE CALIBRATION PROFILE
# ==========================================

profile = {

    "session_id": session_id,

    "open_ear_median": open_ear,

    "closed_ear_median": closed_ear,

    "ear_range": ear_range,

    "closed_threshold": closed_threshold,

    "open_threshold": open_threshold,

    "open_sample_count": len(open_samples),

    "closed_sample_count": len(closed_samples),

    "open_measurement_coverage": open_coverage,

    "closed_measurement_coverage": closed_coverage,

    "open_samples": open_samples,

    "closed_samples": closed_samples,

    "method": "Median-based EAR calibration",

    "validation_status": "Provisional"

}

with open(
    profile_path,
    "w",
    encoding="utf-8"
) as file:

    json.dump(profile, file, indent=4)


# ==========================================
# 12. DISPLAY FINAL SUMMARY
# ==========================================

print("\n--- Personalized EAR Calibration ---")

print("Open-eye samples:", len(open_samples))

print("Closed-eye samples:", len(closed_samples))

print(f"Open-eye median EAR: {open_ear:.4f}")

print(f"Closed-eye median EAR: {closed_ear:.4f}")

print(f"EAR range: {ear_range:.4f}")

print(f"Closed threshold: {closed_threshold:.4f}")

print(f"Open threshold: {open_threshold:.4f}")

print(f"Open coverage: {open_coverage * 100:.2f}%")

print(f"Closed coverage: {closed_coverage * 100:.2f}%")

print("\nCalibration profile saved successfully!")

print("Saved location:", profile_path)

print("Threshold validation is still required.")
#python src/13_eye_transitions.py