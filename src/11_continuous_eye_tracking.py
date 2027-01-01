
import cv2
import mediapipe as mp
import numpy as np
import tensorflow as tf
import time
import csv

from datetime import datetime
from pathlib import Path
from mediapipe.tasks import python
from mediapipe.tasks.python import vision


# ==========================================
# 1. CONFIGURATION
# ==========================================

RIGHT_EYE = [33, 160, 158, 133, 153, 144]
LEFT_EYE = [362, 385, 387, 263, 373, 380]

CNN_THRESHOLD = 0.5

project_path = Path(__file__).resolve().parent.parent

cnn_path = (
    project_path / "models" / "cew_custom_cnn_final.keras"
)

landmarker_path = (
    project_path / "models" / "face_landmarker.task"
)

logs_path = project_path / "logs"
logs_path.mkdir(parents=True, exist_ok=True)

session_id = datetime.now().strftime(
    "%Y%m%d_%H%M%S_%f"
)

csv_path = (
    logs_path / f"eye_tracking_{session_id}.csv"
)


# ==========================================
# 2. LOAD MODELS
# ==========================================

for path in [cnn_path, landmarker_path]:

    if not path.is_file():
        raise FileNotFoundError(path)

model = tf.keras.models.load_model(
    str(cnn_path),
    compile=False
)

print("Custom CNN loaded successfully!")


# ==========================================
# 3. GET EYE LANDMARKS
# ==========================================

def get_eye_points(frame, landmarks, indices):

    height, width = frame.shape[:2]

    return np.array([
        [
            landmarks[i].x * width,
            landmarks[i].y * height
        ]
        for i in indices
    ], dtype=np.float32)


# ==========================================
# 4. CALCULATE EAR
# ==========================================

def calculate_ear(points):

    if not np.isfinite(points).all():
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
# 5. EXTRACT EYE IMAGES
# ==========================================

def extract_eye(frame, points):

    height, width = frame.shape[:2]

    if not np.isfinite(points).all():
        return None, None

    if (
        np.any(points[:, 0] < 0)
        or np.any(points[:, 0] >= width)
        or np.any(points[:, 1] < 0)
        or np.any(points[:, 1] >= height)
    ):
        return None, None

    x_min = int(np.floor(np.min(points[:, 0])))
    x_max = int(np.ceil(np.max(points[:, 0])))

    y_min = int(np.floor(np.min(points[:, 1])))
    y_max = int(np.ceil(np.max(points[:, 1])))

    eye_width = x_max - x_min

    if eye_width < 2:
        return None, None

    padding_x = max(2, int(eye_width * 0.20))
    padding_y = max(2, int(eye_width * 0.35))

    x_min = max(0, x_min - padding_x)
    x_max = min(width, x_max + padding_x)

    y_min = max(0, y_min - padding_y)
    y_max = min(height, y_max + padding_y)

    crop = frame[y_min:y_max, x_min:x_max]

    if crop.size == 0:
        return None, None

    gray = cv2.cvtColor(
        crop,
        cv2.COLOR_BGR2GRAY
    )

    resized = cv2.resize(gray, (24, 24))

    normalized = (
        resized.astype(np.float32) / 255.0
    )

    normalized = normalized.reshape(24, 24, 1)

    return normalized, (
        x_min, y_min, x_max, y_max
    )


# ==========================================
# 6. CLASSIFICATION AND DISPLAY
# ==========================================

def classify_eye(probability):

    if probability >= CNN_THRESHOLD:
        return "CLOSED"

    return "OPEN"


def draw_eye(frame, points, box, state):

    color = (
        (0, 0, 255)
        if state == "CLOSED"
        else (0, 255, 0)
    )

    x1, y1, x2, y2 = box

    cv2.rectangle(
        frame, (x1, y1), (x2, y2), color, 2
    )

    cv2.polylines(
        frame,
        [points.astype(np.int32)],
        True,
        color,
        1
    )

    cv2.putText(
        frame,
        state,
        (x1, max(20, y1 - 10)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        color,
        2
    )


def display_text(frame, text, y, color):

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
# 7. MEDIAPIPE CONFIGURATION
# ==========================================

options = vision.FaceLandmarkerOptions(

    base_options=python.BaseOptions(
        model_asset_path=str(landmarker_path)
    ),

    running_mode=vision.RunningMode.VIDEO,

    num_faces=1,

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
    raise RuntimeError("Unable to open webcam.")

window_name = "Continuous Eye Tracking"

total_frames = 0
valid_frames = 0
logged_rows = 0
previous_timestamp = -1

start_time = time.perf_counter()

print("Continuous eye tracking started.")
print("Recording measurements to CSV.")
print("Press Q or ESC to stop.")


# ==========================================
# 9. CONTINUOUS TRACKING AND CSV LOGGING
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
            "face_detected",
            "valid_measurement",
            "right_ear",
            "left_ear",
            "average_ear",
            "right_closed_score",
            "left_closed_score",
            "right_state",
            "left_state",
            "combined_state"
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

                # Reset values for every frame
                face_detected = 0
                valid = 0

                right_ear = None
                left_ear = None
                average_ear = None

                right_probability = None
                left_probability = None

                right_state = "UNKNOWN"
                left_state = "UNKNOWN"
                combined_state = "UNKNOWN"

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

                if result.face_landmarks:

                    face_detected = 1

                    landmarks = result.face_landmarks[0]

                    right_points = get_eye_points(
                        frame, landmarks, RIGHT_EYE
                    )

                    left_points = get_eye_points(
                        frame, landmarks, LEFT_EYE
                    )

                    right_ear = calculate_ear(
                        right_points
                    )

                    left_ear = calculate_ear(
                        left_points
                    )

                    right_input, right_box = extract_eye(
                        frame, right_points
                    )

                    left_input, left_box = extract_eye(
                        frame, left_points
                    )

                    status = "Invalid eye measurement"

                    if (
                        right_ear is not None
                        and left_ear is not None
                        and right_input is not None
                        and left_input is not None
                    ):

                        eye_batch = np.stack([
                            right_input,
                            left_input
                        ])

                        predictions = model(
                            eye_batch,
                            training=False
                        ).numpy()

                        if np.isfinite(predictions).all():

                            right_probability = float(
                                predictions[0][0]
                            )

                            left_probability = float(
                                predictions[1][0]
                            )

                            right_state = classify_eye(
                                right_probability
                            )

                            left_state = classify_eye(
                                left_probability
                            )

                            average_ear = (
                                right_ear + left_ear
                            ) / 2.0

                            valid = 1
                            valid_frames += 1

                            if (
                                right_state == "OPEN"
                                and left_state == "OPEN"
                            ):
                                combined_state = "BOTH OPEN"

                            elif (
                                right_state == "CLOSED"
                                and left_state == "CLOSED"
                            ):
                                combined_state = "BOTH CLOSED"

                            else:
                                combined_state = "MIXED"

                            draw_eye(
                                frame,
                                right_points,
                                right_box,
                                right_state
                            )

                            draw_eye(
                                frame,
                                left_points,
                                left_box,
                                left_state
                            )

                            status = "Recording eye measurements"

                            display_text(
                                frame,
                                f"Right EAR: {right_ear:.3f}",
                                60,
                                (255, 255, 0)
                            )

                            display_text(
                                frame,
                                f"Left EAR: {left_ear:.3f}",
                                85,
                                (255, 255, 0)
                            )

                            display_text(
                                frame,
                                f"Average EAR: {average_ear:.3f}",
                                110,
                                (0, 255, 255)
                            )

                            display_text(
                                frame,
                                f"CNN State: {combined_state}",
                                140,
                                (255, 255, 255)
                            )

                # Do not treat missing measurements
                # as open or closed eyes
                if not valid:
                    right_ear = None
                    left_ear = None
                    average_ear = None
                    right_probability = None
                    left_probability = None

                # Save every captured frame
                writer.writerow([
                    total_frames,
                    round(elapsed, 6),
                    face_detected,
                    valid,
                    right_ear,
                    left_ear,
                    average_ear,
                    right_probability,
                    left_probability,
                    right_state,
                    left_state,
                    combined_state
                ])

                logged_rows += 1

                # Periodically flush data to disk
                if logged_rows % 30 == 0:
                    csv_file.flush()

                fps = total_frames / max(
                    time.perf_counter() - start_time,
                    0.001
                )

                display_text(
                    frame,
                    status,
                    30,
                    (0, 255, 0) if valid else (0, 0, 255)
                )

                display_text(
                    frame,
                    f"Recorded frames: {logged_rows}",
                    170,
                    (0, 255, 255)
                )

                display_text(
                    frame,
                    f"FPS: {fps:.1f}",
                    frame.shape[0] - 40,
                    (255, 255, 255)
                )

                display_text(
                    frame,
                    f"Time: {elapsed:.1f} seconds",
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

    print("\nTracking stopped manually.")

finally:

    cap.release()
    cv2.destroyAllWindows()

    duration = time.perf_counter() - start_time

    coverage = (
        valid_frames / max(total_frames, 1)
    ) * 100

    print("\n--- Continuous Eye Tracking Summary ---")

    print("Total frames:", total_frames)
    print("Valid frames:", valid_frames)
    print("Invalid frames:", total_frames - valid_frames)
    print("CSV rows written:", logged_rows)

    print(f"Duration: {duration:.2f} seconds")

    print(
        f"Average FPS: "
        f"{total_frames / max(duration, 0.001):.2f}"
    )

    print(f"Measurement coverage: {coverage:.2f}%")

    print("\nCSV file path:", csv_path)

    print("Webcam closed.")
#python src/11_continuous_eye_tracking.py