import cv2
import mediapipe as mp
import numpy as np
import time

from pathlib import Path
from mediapipe.tasks import python
from mediapipe.tasks.python import vision


RIGHT_EYE = [33, 160, 158, 133, 153, 144]
LEFT_EYE = [362, 385, 387, 263, 373, 380]

project_path = Path(__file__).resolve().parent.parent
model_path = project_path / "models" / "face_landmarker.task"

if not model_path.is_file():
    print("Error: Face Landmarker model not found.")
    raise SystemExit(1)


# Extract eye landmark coordinates
def get_eye_points(landmarks, indices, width, height):

    return np.array([
        [
            landmarks[i].x * width,
            landmarks[i].y * height
        ]
        for i in indices
    ], dtype=np.float32)


# Calculate Eye Aspect Ratio
def calculate_ear(points):

    A = np.linalg.norm(points[1] - points[5])
    B = np.linalg.norm(points[2] - points[4])
    C = np.linalg.norm(points[0] - points[3])

    if C < 1e-6:
        return None

    ear = (A + B) / (2.0 * C)

    return ear


# Configure MediaPipe
options = vision.FaceLandmarkerOptions(
    base_options=python.BaseOptions(
        model_asset_path=str(model_path)
    ),
    running_mode=vision.RunningMode.VIDEO,
    num_faces=1,
    min_face_detection_confidence=0.5,
    min_face_presence_confidence=0.5,
    min_tracking_confidence=0.5
)

window_name = "Eye Aspect Ratio Monitoring"

cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Error: Unable to access webcam.")
    cap.release()
    raise SystemExit(1)

start_time = time.perf_counter()
previous_timestamp = -1

print("EAR monitoring started.")
print("Press Q or ESC to exit.")

try:

    with vision.FaceLandmarker.create_from_options(
        options
    ) as landmarker:

        cv2.namedWindow(window_name)

        while True:

            ret, frame = cap.read()

            if not ret:
                print("Unable to capture frame.")
                break

            height, width = frame.shape[:2]

            rgb_frame = cv2.cvtColor(
                frame, cv2.COLOR_BGR2RGB
            )

            mp_image = mp.Image(
                image_format=mp.ImageFormat.SRGB,
                data=rgb_frame
            )

            timestamp_ms = int(
                (time.perf_counter() - start_time)
                * 1000
            )

            timestamp_ms = max(
                timestamp_ms,
                previous_timestamp + 1
            )

            previous_timestamp = timestamp_ms

            result = landmarker.detect_for_video(
                mp_image,
                timestamp_ms
            )

            if result.face_landmarks:

                landmarks = result.face_landmarks[0]

                right_points = get_eye_points(
                    landmarks, RIGHT_EYE,
                    width, height
                )

                left_points = get_eye_points(
                    landmarks, LEFT_EYE,
                    width, height
                )

                right_ear = calculate_ear(right_points)
                left_ear = calculate_ear(left_points)

                # Draw eye contours
                cv2.polylines(
                    frame,
                    [right_points.astype(np.int32)],
                    True,
                    (0, 255, 0),
                    2
                )

                cv2.polylines(
                    frame,
                    [left_points.astype(np.int32)],
                    True,
                    (255, 0, 0),
                    2
                )

                if right_ear is not None and left_ear is not None:

                    average_ear = (
                        right_ear + left_ear
                    ) / 2.0

                    cv2.putText(
                        frame,
                        f"Right EAR: {right_ear:.3f}",
                        (20, 40),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.8,
                        (0, 255, 0),
                        2
                    )

                    cv2.putText(
                        frame,
                        f"Left EAR: {left_ear:.3f}",
                        (20, 80),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.8,
                        (255, 0, 0),
                        2
                    )

                    cv2.putText(
                        frame,
                        f"Average EAR: {average_ear:.3f}",
                        (20, 120),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.8,
                        (0, 255, 255),
                        2
                    )

                else:

                    cv2.putText(
                        frame,
                        "Invalid eye measurement",
                        (20, 40),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.8,
                        (0, 0, 255),
                        2
                    )

            else:

                cv2.putText(
                    frame,
                    "No face detected",
                    (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (0, 0, 255),
                    2
                )

            cv2.imshow(window_name, frame)

            key = cv2.waitKey(1) & 0xFF

            if key in (ord('q'), ord('Q'), 27):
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

    print("Webcam closed successfully!")
#python src/07_eye_aspect_ratio.py