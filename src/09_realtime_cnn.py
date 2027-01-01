import cv2
import mediapipe as mp
import numpy as np
import tensorflow as tf
import time

from pathlib import Path
from mediapipe.tasks import python
from mediapipe.tasks.python import vision


# Eye landmark indices
RIGHT_EYE = [33, 160, 158, 133, 153, 144]
LEFT_EYE = [362, 385, 387, 263, 373, 380]

THRESHOLD = 0.5


# Locate project and model files
project_path = Path(__file__).resolve().parent.parent

cnn_path = (
    project_path / "models" / "cew_custom_cnn_final.keras"
)

landmarker_path = (
    project_path / "models" / "face_landmarker.task"
)


# Verify model files
for model_path in [cnn_path, landmarker_path]:

    if not model_path.is_file():
        print("Model not found:", model_path)
        raise SystemExit(1)


# Load trained Custom CNN
print("Loading Custom CNN...")

model = tf.keras.models.load_model(
    str(cnn_path),
    compile=False
)

print("Custom CNN loaded successfully!")


# Eye extraction and preprocessing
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
        return None, None

    # Add padding
    padding_x = max(2, int(eye_width * 0.20))
    padding_y = max(2, int(eye_width * 0.35))

    x_min = max(0, x_min - padding_x)
    x_max = min(width, x_max + padding_x)

    y_min = max(0, y_min - padding_y)
    y_max = min(height, y_max + padding_y)

    # Reject invalid bounding boxes
    if x_max <= x_min or y_max <= y_min:
        return None, None

    # Extract eye region
    eye_crop = frame[y_min:y_max, x_min:x_max]

    if eye_crop.size == 0:
        return None, None

    # Convert to grayscale
    gray_eye = cv2.cvtColor(
        eye_crop,
        cv2.COLOR_BGR2GRAY
    )

    # Resize to CNN input size
    resized_eye = cv2.resize(
        gray_eye,
        (24, 24)
    )

    # Normalize
    normalized_eye = (
        resized_eye.astype(np.float32) / 255.0
    )

    normalized_eye = normalized_eye.reshape(
        24, 24, 1
    )

    bounding_box = (
        x_min, y_min, x_max, y_max
    )

    return normalized_eye, bounding_box


# Convert model score into eye state
def get_eye_state(probability):

    if probability >= THRESHOLD:
        return "CLOSED", (0, 0, 255)

    return "OPEN", (0, 255, 0)


# Draw prediction around the eye
def draw_prediction(frame, box, state, color):

    x1, y1, x2, y2 = box

    cv2.rectangle(
        frame,
        (x1, y1),
        (x2, y2),
        color,
        2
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


# Configure MediaPipe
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


# Open webcam
window_name = "Real-Time CNN Eye Classification"

cap = cv2.VideoCapture(0)

if not cap.isOpened():

    print("Error: Unable to access webcam.")

    cap.release()

    raise SystemExit(1)


print("Webcam opened successfully!")
print("Real-time CNN classification started.")
print("Press Q or ESC to exit.")

start_time = time.perf_counter()
previous_timestamp = -1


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

            # Convert BGR to RGB
            rgb_frame = cv2.cvtColor(
                frame,
                cv2.COLOR_BGR2RGB
            )

            mp_image = mp.Image(
                image_format=mp.ImageFormat.SRGB,
                data=rgb_frame
            )

            # Generate increasing timestamps
            timestamp_ms = int(
                (time.perf_counter() - start_time)
                * 1000
            )

            timestamp_ms = max(
                timestamp_ms,
                previous_timestamp + 1
            )

            previous_timestamp = timestamp_ms

            # Detect facial landmarks
            result = landmarker.detect_for_video(
                mp_image,
                timestamp_ms
            )

            status = "No face detected"
            status_color = (0, 0, 255)

            if result.face_landmarks:

                landmarks = result.face_landmarks[0]

                # Extract both eyes
                right_input, right_box = extract_eye(
                    frame,
                    landmarks,
                    RIGHT_EYE
                )

                left_input, left_box = extract_eye(
                    frame,
                    landmarks,
                    LEFT_EYE
                )

                status = "Eye extraction incomplete"

                if (
                    right_input is not None
                    and left_input is not None
                ):

                    # Combine both eyes into one batch
                    eye_batch = np.stack(
                        [right_input, left_input],
                        axis=0
                    )

                    # Perform CNN inference
                    predictions = model(
                        eye_batch,
                        training=False
                    ).numpy()

                    right_probability = float(
                        predictions[0][0]
                    )

                    left_probability = float(
                        predictions[1][0]
                    )

                    # Determine eye states
                    right_state, right_color = (
                        get_eye_state(right_probability)
                    )

                    left_state, left_color = (
                        get_eye_state(left_probability)
                    )

                    # Draw predictions
                    draw_prediction(
                        frame,
                        right_box,
                        right_state,
                        right_color
                    )

                    draw_prediction(
                        frame,
                        left_box,
                        left_state,
                        left_color
                    )

                    # Display right eye prediction
                    cv2.putText(
                        frame,
                        f"Right: {right_state} | "
                        f"P(closed): {right_probability:.3f}",
                        (20, 80),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.65,
                        right_color,
                        2
                    )

                    # Display left eye prediction
                    cv2.putText(
                        frame,
                        f"Left: {left_state} | "
                        f"P(closed): {left_probability:.3f}",
                        (20, 120),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.65,
                        left_color,
                        2
                    )

                    status = "CNN Classification Active"
                    status_color = (0, 255, 255)

            # Display system status
            cv2.putText(
                frame,
                status,
                (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                status_color,
                2
            )

            cv2.imshow(window_name, frame)

            # Exit handling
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

#python src/09_realtime_cnn.py