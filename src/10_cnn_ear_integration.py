
import cv2
import mediapipe as mp
import numpy as np
import tensorflow as tf
import time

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


# ==========================================
# 2. LOAD TRAINED MODELS
# ==========================================

for model_path in [cnn_path, landmarker_path]:

    if not model_path.is_file():
        print("Model not found:", model_path)
        raise SystemExit(1)

print("Loading Custom CNN...")

model = tf.keras.models.load_model(
    str(cnn_path),
    compile=False
)

print("Custom CNN loaded successfully!")


# ==========================================
# 3. GET EYE LANDMARK COORDINATES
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

    return points


# ==========================================
# 4. CALCULATE EYE ASPECT RATIO
# ==========================================

def calculate_ear(points):

    p1, p2, p3, p4, p5, p6 = points

    vertical_1 = np.linalg.norm(p2 - p6)
    vertical_2 = np.linalg.norm(p3 - p5)

    horizontal = np.linalg.norm(p1 - p4)

    if horizontal < 2:
        return None

    ear = (
        (vertical_1 + vertical_2)
        / (2.0 * horizontal)
    )

    return float(ear)


# ==========================================
# 5. EXTRACT AND PREPROCESS EYE IMAGES
# ==========================================

def extract_eye(frame, points):

    height, width = frame.shape[:2]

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

    if x_max <= x_min or y_max <= y_min:
        return None, None

    eye_crop = frame[y_min:y_max, x_min:x_max]

    if eye_crop.size == 0:
        return None, None

    gray_eye = cv2.cvtColor(
        eye_crop,
        cv2.COLOR_BGR2GRAY
    )

    resized_eye = cv2.resize(
        gray_eye,
        (24, 24)
    )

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


# ==========================================
# 6. CNN CLASSIFICATION
# ==========================================

def get_eye_state(probability):

    if probability >= CNN_THRESHOLD:
        return "CLOSED", (0, 0, 255)

    return "OPEN", (0, 255, 0)


# ==========================================
# 7. DRAW EYE REGIONS
# ==========================================

def draw_eye(frame, points, box, state, color):

    x1, y1, x2, y2 = box

    cv2.rectangle(
        frame,
        (x1, y1),
        (x2, y2),
        color,
        2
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


# ==========================================
# 8. DISPLAY TEXT
# ==========================================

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
# 9. CONFIGURE MEDIAPIPE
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
# 10. OPEN WEBCAM
# ==========================================

window_name = "Combined CNN and EAR Monitoring"

cap = cv2.VideoCapture(0)

if not cap.isOpened():

    print("Error: Unable to access webcam.")
    cap.release()
    raise SystemExit(1)

print("Webcam opened successfully!")
print("CNN and EAR monitoring started.")
print("Press Q or ESC to exit.")

start_time = time.perf_counter()
previous_timestamp = -1

total_frames = 0
valid_frames = 0


# ==========================================
# 11. REAL-TIME MONITORING
# ==========================================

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

            total_frames += 1

            # Capture timestamp
            elapsed_time = (
                time.perf_counter() - start_time
            )

            timestamp_ms = int(elapsed_time * 1000)

            timestamp_ms = max(
                timestamp_ms,
                previous_timestamp + 1
            )

            previous_timestamp = timestamp_ms

            # Convert frame to RGB
            rgb_frame = cv2.cvtColor(
                frame,
                cv2.COLOR_BGR2RGB
            )

            mp_image = mp.Image(
                image_format=mp.ImageFormat.SRGB,
                data=rgb_frame
            )

            # Detect face landmarks
            result = landmarker.detect_for_video(
                mp_image,
                timestamp_ms
            )

            status = "No face detected"
            status_color = (0, 0, 255)

            if result.face_landmarks:

                landmarks = result.face_landmarks[0]

                # Get eye coordinates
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

                # Calculate EAR
                right_ear = calculate_ear(right_points)
                left_ear = calculate_ear(left_points)

                # Extract eye images
                right_input, right_box = extract_eye(
                    frame,
                    right_points
                )

                left_input, left_box = extract_eye(
                    frame,
                    left_points
                )

                status = "Eye measurements unavailable"

                if (
                    right_input is not None
                    and left_input is not None
                    and right_ear is not None
                    and left_ear is not None
                ):

                    # Calculate average EAR
                    average_ear = (
                        right_ear + left_ear
                    ) / 2.0

                    # Combine both eye images
                    eye_batch = np.stack(
                        [right_input, left_input],
                        axis=0
                    )

                    # CNN inference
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

                    right_state, right_color = (
                        get_eye_state(right_probability)
                    )

                    left_state, left_color = (
                        get_eye_state(left_probability)
                    )

                    valid_frames += 1

                    # Draw eye regions
                    draw_eye(
                        frame,
                        right_points,
                        right_box,
                        right_state,
                        right_color
                    )

                    draw_eye(
                        frame,
                        left_points,
                        left_box,
                        left_state,
                        left_color
                    )

                    # Display CNN predictions
                    display_text(
                        frame,
                        f"Right CNN: {right_state} | "
                        f"P: {right_probability:.3f}",
                        60,
                        right_color
                    )

                    display_text(
                        frame,
                        f"Left CNN: {left_state} | "
                        f"P: {left_probability:.3f}",
                        85,
                        left_color
                    )

                    # Display EAR measurements
                    display_text(
                        frame,
                        f"Right EAR: {right_ear:.3f}",
                        115,
                        (255, 255, 0)
                    )

                    display_text(
                        frame,
                        f"Left EAR: {left_ear:.3f}",
                        140,
                        (255, 255, 0)
                    )

                    display_text(
                        frame,
                        f"Average EAR: {average_ear:.3f}",
                        165,
                        (0, 255, 255)
                    )

                    # Combined CNN state
                    if (
                        right_state == "CLOSED"
                        and left_state == "CLOSED"
                    ):
                        combined_state = "BOTH CLOSED"
                        combined_color = (0, 0, 255)

                    elif (
                        right_state == "OPEN"
                        and left_state == "OPEN"
                    ):
                        combined_state = "BOTH OPEN"
                        combined_color = (0, 255, 0)

                    else:
                        combined_state = "MIXED STATE"
                        combined_color = (0, 165, 255)

                    display_text(
                        frame,
                        f"CNN State: {combined_state}",
                        195,
                        combined_color
                    )

                    status = "CNN + EAR Active"
                    status_color = (0, 255, 255)

            # Calculate average processing FPS
            processing_time = (
                time.perf_counter() - start_time
            )

            fps = total_frames / max(
                processing_time, 0.001
            )

            # Display system information
            display_text(
                frame,
                status,
                30,
                status_color
            )

            display_text(
                frame,
                f"Average FPS: {fps:.1f}",
                frame.shape[0] - 40,
                (255, 255, 255)
            )

            display_text(
                frame,
                f"Time: {elapsed_time:.1f} seconds",
                frame.shape[0] - 15,
                (255, 255, 255)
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


# ==========================================
# 12. RELEASE RESOURCES AND SHOW SUMMARY
# ==========================================

finally:

    cap.release()
    cv2.destroyAllWindows()

    total_time = time.perf_counter() - start_time

    average_fps = total_frames / max(
        total_time, 0.001
    )

    valid_percentage = (
        valid_frames / max(total_frames, 1)
    ) * 100

    print("\n--- CNN + EAR Monitoring Summary ---")

    print("Total frames:", total_frames)
    print("Valid eye measurement frames:", valid_frames)

    print(f"Total time: {total_time:.2f} seconds")
    print(f"Average FPS: {average_fps:.2f}")

    print(
        f"Valid measurement coverage: "
        f"{valid_percentage:.2f}%"
    )

    print("Webcam closed successfully!")
#python src/10_cnn_ear_integration.py