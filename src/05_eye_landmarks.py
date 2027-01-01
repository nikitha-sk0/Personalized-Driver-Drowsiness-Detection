import cv2
import mediapipe as mp
import time
from pathlib import Path
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

# Selected eye landmark indices
RIGHT_EYE = [33, 160, 158, 133, 153, 144]
LEFT_EYE = [362, 385, 387, 263, 373, 380]

# Locate the pretrained model
project_path = Path(__file__).resolve().parent.parent
model_path = project_path / "models" / "face_landmarker.task"

if not model_path.is_file():
    print("Error: Face Landmarker model not found.")
    raise SystemExit(1)

# Configure Face Landmarker
base_options = python.BaseOptions(
    model_asset_path=str(model_path)
)

options = vision.FaceLandmarkerOptions(
    base_options=base_options,
    running_mode=vision.RunningMode.VIDEO,
    num_faces=1,
    min_face_detection_confidence=0.5,
    min_face_presence_confidence=0.5,
    min_tracking_confidence=0.5
)

window_name = "Eye Landmark Detection"

cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Error: Unable to access webcam.")
    cap.release()
    raise SystemExit(1)

start_time = time.perf_counter()
previous_timestamp = -1

print("Eye landmark detection started.")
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
                (time.perf_counter() - start_time) * 1000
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

                # Draw right eye landmarks in green
                for index in RIGHT_EYE:

                    landmark = landmarks[index]

                    x = int(landmark.x * width)
                    y = int(landmark.y * height)

                    cv2.circle(
                        frame,
                        (x, y),
                        3,
                        (0, 255, 0),
                        -1
                    )

                # Draw left eye landmarks in blue
                for index in LEFT_EYE:

                    landmark = landmarks[index]

                    x = int(landmark.x * width)
                    y = int(landmark.y * height)

                    cv2.circle(
                        frame,
                        (x, y),
                        3,
                        (255, 0, 0),
                        -1
                    )

                status = "Both eye regions located"
                color = (0, 255, 0)

                cv2.putText(
                    frame,
                    "Selected landmarks: 12",
                    (20, 80),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    color,
                    2
                )

            else:

                status = "No face detected"
                color = (0, 0, 255)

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

#python src/05_eye_landmarks.py