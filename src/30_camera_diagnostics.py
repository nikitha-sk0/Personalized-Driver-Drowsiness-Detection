
import cv2
import mediapipe as mp
import numpy as np
import time
import hashlib
import json

from pathlib import Path
from datetime import datetime
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

PROJECT = Path(__file__).resolve().parent.parent
MODEL = PROJECT / "models" / "face_landmarker.task"
RESULTS = PROJECT / "results"

RESULTS.mkdir(parents=True, exist_ok=True)

DURATION = 30

RIGHT_EYE = [33, 160, 158, 133, 153, 144]
LEFT_EYE = [362, 385, 387, 263, 373, 380]


def calculate_ear(frame, landmarks, indices):

    h, w = frame.shape[:2]

    points = np.array([
        [landmarks[i].x * w, landmarks[i].y * h]
        for i in indices
    ], dtype=np.float32)

    if not np.isfinite(points).all():
        return None

    if (
        np.any(points[:, 0] < 0)
        or np.any(points[:, 0] >= w)
        or np.any(points[:, 1] < 0)
        or np.any(points[:, 1] >= h)
    ):
        return None

    p1, p2, p3, p4, p5, p6 = points

    horizontal = np.linalg.norm(p1 - p4)

    if horizontal < 2:
        return None

    return float(
        (
            np.linalg.norm(p2 - p6)
            + np.linalg.norm(p3 - p5)
        ) / (2 * horizontal)
    )


options = vision.FaceLandmarkerOptions(
    base_options=python.BaseOptions(
        model_asset_path=str(MODEL)
    ),
    running_mode=vision.RunningMode.VIDEO,
    num_faces=2,
    min_face_detection_confidence=0.5,
    min_face_presence_confidence=0.5,
    min_tracking_confidence=0.5
)

cap = cv2.VideoCapture(0)

if not cap.isOpened():
    cap.release()
    raise RuntimeError("Unable to open webcam.")

reported_fps = cap.get(cv2.CAP_PROP_FPS)

total_frames = 0
valid_frames = 0

image_pairs = 0
duplicate_images = 0

ear_pairs = 0
duplicate_ear = 0

duplicate_ear_changed_image = 0
changed_image_valid_pairs = 0

previous_hash = None
previous_ear = None
previous_timestamp = -1

intervals = []
previous_time = None

stop_reason = "INTERRUPTED"

print("\n--- Camera Diagnostics ---")
print("Duration: 30 seconds")
print("Look at the screen and blink naturally.")

try:

    with vision.FaceLandmarker.create_from_options(
        options
    ) as landmarker:

        # Warm up the camera and landmarker.
        warmup_start = time.perf_counter()

        while time.perf_counter() - warmup_start < 3:

            ret, frame = cap.read()

            if not ret:
                raise RuntimeError("Camera warmup failed.")

            rgb = cv2.cvtColor(
                frame, cv2.COLOR_BGR2RGB
            )

            timestamp = max(
                int(
                    (time.perf_counter() - warmup_start)
                    * 1000
                ),
                previous_timestamp + 1
            )

            previous_timestamp = timestamp

            landmarker.detect_for_video(
                mp.Image(
                    image_format=mp.ImageFormat.SRGB,
                    data=rgb
                ),
                timestamp
            )

        start = time.perf_counter()
        timestamp_offset = previous_timestamp + 1

        while True:

            if time.perf_counter() - start >= DURATION:
                stop_reason = "TARGET_DURATION_REACHED"
                break

            ret, frame = cap.read()

            if not ret:
                stop_reason = "CAMERA_FAILURE"
                break

            elapsed = time.perf_counter() - start

            total_frames += 1

            if previous_time is not None:
                intervals.append(
                    elapsed - previous_time
                )

            previous_time = elapsed

            # Compare the raw camera image before drawing.
            frame_hash = hashlib.sha256(
                frame.tobytes()
            ).hexdigest()

            same_image = False

            if previous_hash is not None:

                image_pairs += 1

                same_image = (
                    frame_hash == previous_hash
                )

                if same_image:
                    duplicate_images += 1

            timestamp = max(
                timestamp_offset + int(elapsed * 1000),
                previous_timestamp + 1
            )

            previous_timestamp = timestamp

            rgb = cv2.cvtColor(
                frame, cv2.COLOR_BGR2RGB
            )

            result = landmarker.detect_for_video(
                mp.Image(
                    image_format=mp.ImageFormat.SRGB,
                    data=rgb
                ),
                timestamp
            )

            ear = None

            if len(result.face_landmarks) == 1:

                landmarks = result.face_landmarks[0]

                right = calculate_ear(
                    frame, landmarks, RIGHT_EYE
                )

                left = calculate_ear(
                    frame, landmarks, LEFT_EYE
                )

                if right is not None and left is not None:

                    ear = (right + left) / 2
                    valid_frames += 1

            if ear is not None and previous_ear is not None:

                ear_pairs += 1

                same_ear = ear == previous_ear

                if same_ear:
                    duplicate_ear += 1

                if not same_image:

                    changed_image_valid_pairs += 1

                    if same_ear:
                        duplicate_ear_changed_image += 1

            previous_hash = frame_hash
            previous_ear = ear

            remaining = max(
                0, DURATION - elapsed
            )

            cv2.putText(
                frame,
                f"Remaining: {remaining:.1f}s",
                (15, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 255),
                2
            )

            cv2.putText(
                frame,
                f"Frames: {total_frames}",
                (15, 65),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 0),
                2
            )

            cv2.putText(
                frame,
                f"Duplicate images: {duplicate_images}",
                (15, 100),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 165, 255),
                2
            )

            cv2.imshow("Camera Diagnostics", frame)

            key = cv2.waitKey(1) & 0xFF

            if key in (ord("q"), ord("Q"), 27):
                stop_reason = "USER_STOPPED"
                break

except KeyboardInterrupt:

    stop_reason = "USER_STOPPED"

finally:

    cap.release()
    cv2.destroyAllWindows()


def percentage(count, total):

    return round(100 * count / total, 4) if total else None


duration = time.perf_counter() - start

report = {
    "stop_reason": stop_reason,
    "duration_seconds": duration,
    "camera_reported_fps": reported_fps,
    "processing_fps": total_frames / max(duration, 0.001),
    "total_frames": total_frames,
    "valid_frames": valid_frames,
    "valid_frame_percent": percentage(
        valid_frames, total_frames
    ),
    "comparable_image_pairs": image_pairs,
    "identical_image_pairs": duplicate_images,
    "identical_image_percent": percentage(
        duplicate_images, image_pairs
    ),
    "comparable_ear_pairs": ear_pairs,
    "identical_ear_pairs": duplicate_ear,
    "identical_ear_percent": percentage(
        duplicate_ear, ear_pairs
    ),
    "changed_image_valid_pairs": changed_image_valid_pairs,
    "identical_ear_with_changed_image":
        duplicate_ear_changed_image,
    "identical_ear_with_changed_image_percent":
        percentage(
            duplicate_ear_changed_image,
            changed_image_valid_pairs
        ),
    "median_frame_interval_ms": (
        float(np.median(intervals) * 1000)
        if intervals else None
    )
}

session_id = datetime.now().strftime(
    "%Y%m%d_%H%M%S_%f"
)

report_path = (
    RESULTS / f"camera_diagnostics_{session_id}.json"
)

report_path.write_text(
    json.dumps(report, indent=2),
    encoding="utf-8"
)

print("\n--- Camera Diagnostic Results ---")
print(json.dumps(report, indent=2))

print("\nReport saved:", report_path)
print("Camera diagnostics completed.")
#python -m py_compile src/30_camera_diagnostics.py
#python src/30_camera_diagnostics.py