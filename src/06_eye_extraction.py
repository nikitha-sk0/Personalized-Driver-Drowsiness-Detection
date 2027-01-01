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


# Function to extract an individual eye
def extract_eye(frame, landmarks, indices):

    height, width = frame.shape[:2]

    points = np.array([
        [
            landmarks[i].x * width,
            landmarks[i].y * height
        ]
        for i in indices
    ])

    x_min = int(np.floor(np.min(points[:, 0])))
    x_max = int(np.ceil(np.max(points[:, 0])))
    y_min = int(np.floor(np.min(points[:, 1])))
    y_max = int(np.ceil(np.max(points[:, 1])))

    eye_width = x_max - x_min

    if eye_width < 2:
        return None, None, None

    # Add padding around the eye
    padding_x = max(2, int(eye_width * 0.20))
    padding_y = max(2, int(eye_width * 0.35))

    x_min = max(0, x_min - padding_x)
    x_max = min(width, x_max + padding_x)

    y_min = max(0, y_min - padding_y)
    y_max = min(height, y_max + padding_y)

    # Crop the eye region
    eye_crop = frame[y_min:y_max, x_min:x_max]

    if eye_crop.size == 0:
        return None, None, None

    # Convert to grayscale
    gray_eye = cv2.cvtColor(
        eye_crop, cv2.COLOR_BGR2GRAY
    )

    # Resize to CNN input dimensions
    resized_eye = cv2.resize(gray_eye, (24, 24))

    # Normalize pixel values
    normalized_eye = resized_eye.astype(
        np.float32
    ) / 255.0

    # Add channel dimension
    normalized_eye = normalized_eye.reshape(
        24, 24, 1
    )

    bounding_box = (
        x_min, y_min, x_max, y_max
    )

    return resized_eye, normalized_eye, bounding_box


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

window_name = "Eye Region Extraction"

cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Error: Unable to access webcam.")
    cap.release()
    raise SystemExit(1)

start_time = time.perf_counter()
previous_timestamp = -1

print("Eye extraction started.")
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

            # Create blank eye previews
            right_preview = np.zeros(
                (144, 144), dtype=np.uint8
            )

            left_preview = np.zeros(
                (144, 144), dtype=np.uint8
            )

            status = "No face detected"
            color = (0, 0, 255)

            if result.face_landmarks:

                landmarks = result.face_landmarks[0]

                # Extract both eyes before drawing
                right_eye, right_input, right_box = (
                    extract_eye(
                        frame, landmarks, RIGHT_EYE
                    )
                )

                left_eye, left_input, left_box = (
                    extract_eye(
                        frame, landmarks, LEFT_EYE
                    )
                )

                status = "Eye extraction incomplete"

                if right_eye is not None:

                    x1, y1, x2, y2 = right_box

                    cv2.rectangle(
                        frame,
                        (x1, y1),
                        (x2, y2),
                        (0, 255, 0),
                        2
                    )

                    right_preview = cv2.resize(
                        right_eye,
                        (144, 144),
                        interpolation=cv2.INTER_NEAREST
                    )

                if left_eye is not None:

                    x1, y1, x2, y2 = left_box

                    cv2.rectangle(
                        frame,
                        (x1, y1),
                        (x2, y2),
                        (255, 0, 0),
                        2
                    )

                    left_preview = cv2.resize(
                        left_eye,
                        (144, 144),
                        interpolation=cv2.INTER_NEAREST
                    )

                if (
                    right_input is not None
                    and left_input is not None
                ):
                    status = "Both eyes extracted"
                    color = (0, 255, 0)

            cv2.putText(
                frame,
                status,
                (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                color,
                2
            )

            cv2.imshow(window_name, frame)

            cv2.imshow(
                "Right Eye - 24x24 Preview",
                right_preview
            )

            cv2.imshow(
                "Left Eye - 24x24 Preview",
                left_preview
            )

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

#python src/06_eye_extraction.pyqQqqq