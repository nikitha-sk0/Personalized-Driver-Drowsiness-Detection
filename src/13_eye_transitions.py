
import cv2
import mediapipe as mp
import numpy as np
import time
import json
import csv

from pathlib import Path
from datetime import datetime
from mediapipe.tasks import python
from mediapipe.tasks.python import vision


# ==========================================
# 1. CONFIGURATION
# ==========================================

RIGHT_EYE = [33, 160, 158, 133, 153, 144]
LEFT_EYE = [362, 385, 387, 263, 373, 380]

project_path = Path(__file__).resolve().parent.parent

baseline_path = project_path / "baseline"
logs_path = project_path / "logs"

logs_path.mkdir(parents=True, exist_ok=True)

landmarker_path = (
    project_path / "models" / "face_landmarker.task"
)

session_id = datetime.now().strftime(
    "%Y%m%d_%H%M%S_%f"
)

csv_path = (
    logs_path / f"eye_transitions_{session_id}.csv"
)

MAX_FRAME_GAP = 0.20


# ==========================================
# 2. LOAD CALIBRATION PROFILE
# ==========================================

profiles = list(
    baseline_path.glob("ear_calibration_*.json")
)

if not profiles:
    raise FileNotFoundError(
        "No EAR calibration profile found."
    )

profile_path = max(
    profiles,
    key=lambda p: p.name
)

with open(
    profile_path,
    "r",
    encoding="utf-8"
) as file:

    profile = json.load(file)

OPEN_THRESHOLD = float(
    profile["open_threshold"]
)

CLOSED_THRESHOLD = float(
    profile["closed_threshold"]
)

if not (
    0 <= CLOSED_THRESHOLD < OPEN_THRESHOLD
):
    raise ValueError("Invalid EAR thresholds.")

print("Calibration profile loaded successfully!")
print("Profile:", profile_path.name)
print(f"Open threshold: {OPEN_THRESHOLD:.4f}")
print(f"Closed threshold: {CLOSED_THRESHOLD:.4f}")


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

    return float(
        (vertical_1 + vertical_2)
        / (2.0 * horizontal)
    )


# ==========================================
# 5. EYE STATE MACHINE
# ==========================================

def detect_eye_state(ear, previous_state):

    if ear is None:
        return "UNKNOWN"

    if ear >= OPEN_THRESHOLD:
        return "OPEN"

    if ear <= CLOSED_THRESHOLD:
        return "CLOSED"

    # EAR is between both thresholds

    if previous_state in ("OPEN", "CLOSING"):
        return "CLOSING"

    if previous_state in ("CLOSED", "REOPENING"):
        return "REOPENING"

    return "UNKNOWN"


# ==========================================
# 6. DISPLAY FUNCTIONS
# ==========================================

COLORS = {
    "OPEN": (0, 255, 0),
    "CLOSING": (0, 165, 255),
    "CLOSED": (0, 0, 255),
    "REOPENING": (255, 200, 0),
    "UNKNOWN": (180, 180, 180)
}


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
# 7. MEDIAPIPE CONFIGURATION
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
# 8. OPEN WEBCAM
# ==========================================

cap = cv2.VideoCapture(0)

if not cap.isOpened():

    cap.release()

    raise RuntimeError(
        "Unable to open webcam."
    )

window_name = "Eye Transition Detection"

previous_state = "UNKNOWN"
previous_timestamp = -1
previous_frame_time = None

total_frames = 0
valid_frames = 0
transition_count = 0

state_counts = {
    state: 0 for state in COLORS
}

start_time = time.perf_counter()

print("\nEye transition detection started.")
print("Use the same person who was calibrated.")
print("Press Q or ESC to stop.")


# ==========================================
# 9. CONTINUOUS STATE DETECTION
# ==========================================

try:

    with open(
        csv_path,
        "w",
        newline="",
        encoding="utf-8"
    ) as csv_file:

        writer = csv.writer(csv_file)

        writer.writerow([
            "frame_number",
            "timestamp_seconds",
            "right_ear",
            "left_ear",
            "average_ear",
            "valid_measurement",
            "previous_state",
            "current_state",
            "state_changed",
            "status"
        ])

        with vision.FaceLandmarker.create_from_options(
            options
        ) as landmarker:

            cv2.namedWindow(window_name)

            while True:

                ret, frame = cap.read()

                if not ret:
                    print("Frame capture failed.")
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

                # Reset state after a large time gap

                if previous_frame_time is not None:

                    gap = elapsed - previous_frame_time

                    if gap > MAX_FRAME_GAP:
                        previous_state = "UNKNOWN"

                previous_frame_time = elapsed

                right_ear = None
                left_ear = None
                average_ear = None

                valid = 0

                current_state = "UNKNOWN"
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

                if len(result.face_landmarks) > 1:

                    status = "Multiple faces detected"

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

                        valid = 1
                        valid_frames += 1

                        current_state = detect_eye_state(
                            average_ear,
                            previous_state
                        )

                        status = "Eye tracking active"

                        color = COLORS[current_state]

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
                            f"Right EAR: {right_ear:.3f}",
                            65,
                            (255, 255, 0)
                        )

                        display_text(
                            frame,
                            f"Left EAR: {left_ear:.3f}",
                            90,
                            (255, 255, 0)
                        )

                        display_text(
                            frame,
                            f"Average EAR: {average_ear:.3f}",
                            115,
                            (0, 255, 255)
                        )

                # Detect state changes

                state_changed = int(
                    current_state != previous_state
                )

                if state_changed:

                    transition_count += 1

                    print(
                        f"{elapsed:.3f}s | "
                        f"{previous_state} -> "
                        f"{current_state}"
                    )

                state_counts[current_state] += 1

                # Save frame measurements

                writer.writerow([
                    total_frames,
                    round(elapsed, 6),
                    right_ear,
                    left_ear,
                    average_ear,
                    valid,
                    previous_state,
                    current_state,
                    state_changed,
                    status
                ])

                if total_frames % 30 == 0:
                    csv_file.flush()

                previous_state = current_state

                # Display results

                display_text(
                    frame,
                    status,
                    30,
                    (0, 255, 0) if valid else (0, 0, 255)
                )

                display_text(
                    frame,
                    f"State: {current_state}",
                    150,
                    COLORS[current_state]
                )

                display_text(
                    frame,
                    f"Open threshold: {OPEN_THRESHOLD:.4f}",
                    185,
                    (0, 255, 0)
                )

                display_text(
                    frame,
                    f"Closed threshold: {CLOSED_THRESHOLD:.4f}",
                    210,
                    (0, 0, 255)
                )

                display_text(
                    frame,
                    f"State changes: {transition_count}",
                    245,
                    (255, 255, 255)
                )

                fps = total_frames / max(
                    time.perf_counter() - start_time,
                    0.001
                )

                display_text(
                    frame,
                    f"FPS: {fps:.1f}",
                    frame.shape[0] - 40,
                    (255, 255, 255)
                )

                display_text(
                    frame,
                    f"Time: {elapsed:.1f}s",
                    frame.shape[0] - 15,
                    (255, 255, 255)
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

    print("\nProgram stopped manually.")

finally:

    cap.release()
    cv2.destroyAllWindows()

    duration = time.perf_counter() - start_time

    print("\n--- Eye Transition Summary ---")

    print("Total frames:", total_frames)
    print("Valid frames:", valid_frames)
    print("State changes:", transition_count)

    for state, count in state_counts.items():

        print(f"{state} frames: {count}")

    print(f"Duration: {duration:.2f} seconds")

    print(
        f"Average FPS: "
        f"{total_frames / max(duration, 0.001):.2f}"
    )

    print(
        f"Measurement coverage: "
        f"{100 * valid_frames / max(total_frames, 1):.2f}%"
    )

    print("\nTransition data saved to:")
    print(csv_path)

    print("Webcam closed successfully!")
