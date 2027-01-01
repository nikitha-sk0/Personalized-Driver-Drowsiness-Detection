
import cv2
import time
import hashlib
import json
import numpy as np

from pathlib import Path
from datetime import datetime

PROJECT = Path(__file__).resolve().parent.parent
RESULTS = PROJECT / "results"

RESULTS.mkdir(parents=True, exist_ok=True)

TEST_DURATION = 15

BACKENDS = [
    ("DEFAULT", cv2.CAP_ANY),
    ("DIRECTSHOW", cv2.CAP_DSHOW),
    ("MEDIA_FOUNDATION", cv2.CAP_MSMF)
]


def test_backend(name, backend):

    print(f"\n--- Testing {name} ---")

    cap = cv2.VideoCapture(0, backend)

    if not cap.isOpened():
        cap.release()

        return {
            "backend": name,
            "status": "CAMERA_OPEN_FAILED"
        }

    try:

        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        cap.set(cv2.CAP_PROP_FPS, 30)

        actual_backend = cap.getBackendName()
        reported_fps = cap.get(cv2.CAP_PROP_FPS)

        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        # Warm up the camera
        warmup_start = time.perf_counter()

        while time.perf_counter() - warmup_start < 3:

            ret, frame = cap.read()

            if not ret:
                return {
                    "backend": name,
                    "status": "WARMUP_FAILED"
                }

        total_frames = 0
        duplicate_frames = 0

        previous_hash = None
        previous_time = None

        intervals = []

        stop_reason = "TARGET_DURATION_REACHED"

        start = time.perf_counter()

        while time.perf_counter() - start < TEST_DURATION:

            ret, frame = cap.read()

            if not ret:
                stop_reason = "CAMERA_READ_FAILED"
                break

            now = time.perf_counter()

            total_frames += 1

            if previous_time is not None:
                intervals.append(now - previous_time)

            previous_time = now

            frame_hash = hashlib.sha256(
                frame.tobytes()
            ).hexdigest()

            if previous_hash is not None:

                if frame_hash == previous_hash:
                    duplicate_frames += 1

            previous_hash = frame_hash

            remaining = max(
                0, TEST_DURATION - (now - start)
            )

            cv2.putText(
                frame,
                f"Backend: {name}",
                (15, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 0),
                2
            )

            cv2.putText(
                frame,
                f"Remaining: {remaining:.1f}s",
                (15, 65),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 255),
                2
            )

            cv2.putText(
                frame,
                f"Duplicate frames: {duplicate_frames}",
                (15, 100),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 165, 255),
                2
            )

            cv2.imshow("Camera Backend Test", frame)

            key = cv2.waitKey(1) & 0xFF

            if key in (ord("q"), ord("Q"), 27):
                stop_reason = "USER_STOPPED"
                break

        # Calculate duration before camera cleanup
        duration = time.perf_counter() - start

        comparable_pairs = max(0, total_frames - 1)

        changed_pairs = comparable_pairs - duplicate_frames

        duplicate_percent = (
            duplicate_frames / comparable_pairs * 100
            if comparable_pairs else None
        )

        report = {
            "backend": name,
            "actual_backend": actual_backend,
            "status": stop_reason,
            "resolution": [width, height],
            "reported_fps": reported_fps,
            "capture_duration_seconds": duration,
            "total_frames": total_frames,
            "comparable_pairs": comparable_pairs,
            "duplicate_image_pairs": duplicate_frames,
            "changed_image_pairs": changed_pairs,
            "duplicate_percent": duplicate_percent,
            "capture_loop_fps":
                total_frames / max(duration, 0.001),
            "changed_image_pairs_per_second":
                changed_pairs / max(duration, 0.001),
            "median_frame_interval_ms": (
                float(np.median(intervals) * 1000)
                if intervals else None
            ),
            "p95_frame_interval_ms": (
                float(np.percentile(intervals, 95) * 1000)
                if intervals else None
            )
        }

        return report

    finally:

        cap.release()
        cv2.destroyAllWindows()


reports = []

print("\nWINDOWS CAMERA BACKEND COMPARISON")
print("Three tests, 15 seconds each.")
print("No participant or face detection required.")
print("Keep lighting and camera position consistent.")

for name, backend in BACKENDS:

    try:
        report = test_backend(name, backend)

    except Exception as error:

        report = {
            "backend": name,
            "status": "ERROR",
            "message": str(error)
        }

    reports.append(report)

    print(json.dumps(report, indent=2))

    time.sleep(2)


session_id = datetime.now().strftime(
    "%Y%m%d_%H%M%S_%f"
)

report_path = (
    RESULTS / f"camera_backend_test_{session_id}.json"
)

report_path.write_text(
    json.dumps(reports, indent=2),
    encoding="utf-8"
)

print("\n--- FINAL COMPARISON ---")

for report in reports:

    print(json.dumps(report, indent=2))

print("\nReport saved:", report_path)
print("Camera backend testing completed.")

#python -m py_compile src/31_camera_backend_test.py
#python src/31_camera_backend_test.py