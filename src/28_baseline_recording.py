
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

MAX_FRAME_GAP = 0.20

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
    logs_path / f"blink_events_{session_id}.csv"
)

# ==========================================
# 2. LOAD PARTICIPANT-SPECIFIC CALIBRATION
# ==========================================

frame_csv_path = (
    logs_path / f"synchronized_frames_{session_id}.csv"
)

metadata_path = (
    logs_path / f"synchronized_session_{session_id}.json"
)

# Select participant
PARTICIPANT_ID = "P001"
BASELINE_SESSION_NUMBER = 1
RECORDING_TYPE = "BASELINE"
STOP_REASON = "INTERRUPTED"
participant_profile_path = (
    baseline_path
    / "profiles"
    / PARTICIPANT_ID
    / "profile.json"
)

if not participant_profile_path.exists():
    raise FileNotFoundError(
        f"Profile not found for {PARTICIPANT_ID}"
    )

with open(
    participant_profile_path,
    "r",
    encoding="utf-8"
) as file:

    participant_profile = json.load(file)

# Verify participant consent
if participant_profile.get("consent_confirmed") is not True:
    raise ValueError("Participant consent not confirmed.")
# Verify baseline recording eligibility

if participant_profile["participant_id"] != PARTICIPANT_ID:
    raise ValueError("Participant ID mismatch.")

if participant_profile["calibration_status"] != "CONTROLLED_TEST_PASSED":
    raise ValueError("Controlled calibration test is required.")

if participant_profile["baseline_status"] != "PENDING":
    raise ValueError("Participant baseline is not pending.")

TARGET_DURATION = int(
    participant_profile["session_duration_seconds"]
)

REQUIRED_SESSIONS = int(
    participant_profile["required_sessions"]
)

MINIMUM_TIME_COVERAGE = float(
    participant_profile["minimum_time_coverage_percent"]
)

if not 1 <= BASELINE_SESSION_NUMBER <= REQUIRED_SESSIONS:
    raise ValueError("Invalid baseline session number.")

if BASELINE_SESSION_NUMBER != participant_profile["completed_sessions"] + 1:
    raise ValueError("Previous baseline session must be accepted first.")

if TARGET_DURATION <= 0:
    raise ValueError("Invalid recording duration.")

print("\n--- Baseline Recording Configuration ---")
print("Participant:", PARTICIPANT_ID)
print("Baseline session:", BASELINE_SESSION_NUMBER)
print("Required sessions:", REQUIRED_SESSIONS)
print("Target duration:", TARGET_DURATION, "seconds")
print("Minimum time coverage:", MINIMUM_TIME_COVERAGE, "%")

# Get linked calibration session
calibration_session_id = participant_profile.get(
    "calibration_session_id"
)

if not calibration_session_id:
    raise ValueError(
        "No calibration linked to this participant."
    )

# Load the exact linked calibration
profile_path = (
    baseline_path
    / f"ear_calibration_{calibration_session_id}.json"
)

if not profile_path.exists():
    raise FileNotFoundError(
        f"Linked calibration not found: {profile_path}"
    )

with open(
    profile_path,
    "r",
    encoding="utf-8"
) as file:

    profile = json.load(file)

if profile.get("session_id") != calibration_session_id:
    raise ValueError("Calibration session ID mismatch.")

# Extract personalized thresholds
OPEN_THRESHOLD = float(
    profile["open_threshold"]
)

CLOSED_THRESHOLD = float(
    profile["closed_threshold"]
)

if not 0 <= CLOSED_THRESHOLD < OPEN_THRESHOLD:
    raise ValueError("Invalid calibration thresholds.")

# Cross-check participant profile thresholds
linked_thresholds = participant_profile[
    "calibration_thresholds"
]

if not np.isclose(
    OPEN_THRESHOLD,
    float(linked_thresholds["open_threshold"]),
    rtol=0,
    atol=1e-8
):
    raise ValueError("Open threshold mismatch.")

if not np.isclose(
    CLOSED_THRESHOLD,
    float(linked_thresholds["closed_threshold"]),
    rtol=0,
    atol=1e-8
):
    raise ValueError("Closed threshold mismatch.")

# Display calibration details
print("\n--- Participant Calibration Loaded ---")

print("Participant:", PARTICIPANT_ID)
print("Calibration file:", profile_path.name)

print(
    f"Open threshold: {OPEN_THRESHOLD:.4f}"
)

print(
    f"Closed threshold: {CLOSED_THRESHOLD:.4f}"
)

print(
    "Calibration status:",
    participant_profile.get("calibration_status")
)

print("Participant-specific calibration loaded!")



# ==========================================
# 3. EXTRACT EYE LANDMARKS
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
# 5. BLINK EVENT DETECTOR
# ==========================================

class BlinkDetector:

    def __init__(self):

        self.state = "UNKNOWN"

        self.t1 = None
        self.t2 = None
        self.t3 = None

        self.previous_ear = None
        self.previous_time = None

        self.blink_count = 0
        self.rejected_count = 0

    def reset(self):

        if self.t1 is not None:
            self.rejected_count += 1

        self.state = "UNKNOWN"

        self.t1 = None
        self.t2 = None
        self.t3 = None

        self.previous_ear = None
        self.previous_time = None

    def crossing_time(self, ear, timestamp, threshold):

        if (
            self.previous_ear is None
            or self.previous_time is None
        ):
            return timestamp

        difference = ear - self.previous_ear

        if abs(difference) < 1e-8:
            return timestamp

        fraction = (
            threshold - self.previous_ear
        ) / difference

        fraction = float(
            np.clip(fraction, 0.0, 1.0)
        )

        return self.previous_time + fraction * (
            timestamp - self.previous_time
        )

    def update(self, ear, timestamp):

        if ear is None:

            self.reset()
            return None

        if self.previous_time is not None:

            gap = timestamp - self.previous_time

            if gap > MAX_FRAME_GAP or gap <= 0:
                self.reset()

        event = None

        # Wait for a confirmed open-eye state

        if self.state == "UNKNOWN":

            if ear >= OPEN_THRESHOLD:
                self.state = "OPEN"

        # Detect beginning of closure

        elif self.state == "OPEN":

            if ear < OPEN_THRESHOLD:

                self.t1 = self.crossing_time(
                    ear,
                    timestamp,
                    OPEN_THRESHOLD
                )

                self.state = "CLOSING"

                # Fast closure may skip a state

                if ear <= CLOSED_THRESHOLD:

                    self.t2 = self.crossing_time(
                        ear,
                        timestamp,
                        CLOSED_THRESHOLD
                    )

                    self.state = "CLOSED"

        # Detect fully closed threshold

        elif self.state == "CLOSING":

            if ear <= CLOSED_THRESHOLD:

                self.t2 = self.crossing_time(
                    ear,
                    timestamp,
                    CLOSED_THRESHOLD
                )

                self.state = "CLOSED"

            elif ear >= OPEN_THRESHOLD:

                # Partial closure: not a complete blink

                self.rejected_count += 1

                self.t1 = None
                self.t2 = None
                self.t3 = None

                self.state = "OPEN"

        # Detect beginning of reopening

        elif self.state == "CLOSED":

            if ear > CLOSED_THRESHOLD:

                self.t3 = self.crossing_time(
                    ear,
                    timestamp,
                    CLOSED_THRESHOLD
                )

                self.state = "REOPENING"

        # Detect complete reopening

        if self.state == "REOPENING":

            if ear >= OPEN_THRESHOLD:

                t4 = self.crossing_time(
                    ear,
                    timestamp,
                    OPEN_THRESHOLD
                )

                if (
                    self.t1 is not None
                    and self.t2 is not None
                    and self.t3 is not None
                    and self.t1 <= self.t2
                    <= self.t3 <= t4
                    and t4 > self.t1
                ):

                    self.blink_count += 1

                    event = {

                        "event_id": self.blink_count,

                        "start_time": self.t1,

                        "closed_start": self.t2,

                        "reopening_start": self.t3,

                        "end_time": t4,

                        "closing_time": (
                            self.t2 - self.t1
                        ),

                        "closed_eye_time": (
                            self.t3 - self.t2
                        ),

                        "reopening_time": (
                            t4 - self.t3
                        ),

                        "blink_duration": (
                            t4 - self.t1
                        )

                    }

                else:

                    self.rejected_count += 1

                self.t1 = None
                self.t2 = None
                self.t3 = None

                self.state = "OPEN"

            elif ear <= CLOSED_THRESHOLD:

                # Ambiguous reopening followed by
                # another closure: reject the event

                self.reset()

        self.previous_ear = ear
        self.previous_time = timestamp

        return event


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
        0.60,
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
# 8. INITIALIZE WEBCAM
# ==========================================

cap = cv2.VideoCapture(0)

if not cap.isOpened():

    cap.release()

    raise RuntimeError(
        "Unable to open webcam."
    )

detector = BlinkDetector()

window_name = "Synchronized Eye Recording"

total_frames = 0
valid_frames = 0

previous_timestamp = -1

events = []
last_event = None

start_time = time.perf_counter()

print("\nBlink event detection started.")
print("Only one calibrated person should be visible.")
print("Press Q or ESC to stop.")


# ==========================================
# 9. CONTINUOUS BLINK DETECTION
# ==========================================

try:

    with open(
        csv_path,
        "w",
        newline="",
        encoding="utf-8"
    ) as csv_file, open(
        frame_csv_path, "w", newline="", encoding="utf-8"
    ) as frame_file:

        fieldnames = [

            "event_id",
            "start_time",
            "closed_start",
            "reopening_start",
            "end_time",
            "closing_time",
            "closed_eye_time",
            "reopening_time",
            "blink_duration"

        ]

        writer = csv.DictWriter(
            csv_file,
            fieldnames=fieldnames
        )

        writer.writeheader()
        frame_writer = csv.DictWriter(frame_file, fieldnames=[
            "session_id", "frame_number", "timestamp_seconds",
            "face_count", "valid_measurement", "right_ear", "left_ear",
            "average_ear", "previous_state", "current_state",
            "state_changed", "status", "event_id"
        ])
        frame_writer.writeheader()

        with vision.FaceLandmarker.create_from_options(
            options
        ) as landmarker:

            cv2.namedWindow(window_name)
            start_time = time.perf_counter()

            while True:
                if time.perf_counter() - start_time >= TARGET_DURATION:
                    STOP_REASON = "TARGET_DURATION_REACHED"
                    print("\nTarget recording duration completed.")
                    break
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

                average_ear = None
                right_ear = None
                left_ear = None

                right_points = None
                left_points = None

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

                        valid_frames += 1

                        status = "Eye tracking active"

                # Update blink detector

                previous_state = detector.state
                event = detector.update(
                    average_ear,
                    elapsed
                )

                frame_writer.writerow({
                    "session_id": session_id,
                    "frame_number": total_frames,
                    "timestamp_seconds": round(elapsed, 6),
                    "face_count": len(result.face_landmarks),
                    "valid_measurement": int(average_ear is not None),
                    "right_ear": right_ear,
                    "left_ear": left_ear,
                    "average_ear": average_ear,
                    "previous_state": previous_state,
                    "current_state": detector.state,
                    "state_changed": int(previous_state != detector.state),
                    "status": status,
                    "event_id": event["event_id"] if event else ""
                })
                if total_frames % 30 == 0 or event is not None:
                    frame_file.flush()

                # Save completed event

                if event is not None:

                    events.append(event)

                    last_event = event

                    writer.writerow({
                        key: round(value, 6)
                        if isinstance(value, float)
                        else value
                        for key, value in event.items()
                    })

                    csv_file.flush()

                    print(
                        f"\nEvent {event['event_id']} "
                        f"detected!"
                    )

                    print(
                        f"Closing time: "
                        f"{event['closing_time']:.3f}s"
                    )

                    print(
                        f"Closed-eye time: "
                        f"{event['closed_eye_time']:.3f}s"
                    )

                    print(
                        f"Reopening time: "
                        f"{event['reopening_time']:.3f}s"
                    )

                    print(
                        f"Total duration: "
                        f"{event['blink_duration']:.3f}s"
                    )

                # Draw eye landmarks

                color = COLORS[detector.state]

                if average_ear is not None:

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
                        f"Average EAR: {average_ear:.3f}",
                        65,
                        (0, 255, 255)
                    )

                # Display monitoring information

                display_text(
                    frame,
                    status,
                    30,
                    (0, 255, 0)
                    if average_ear is not None
                    else (0, 0, 255)
                )

                display_text(
                    frame,
                    f"State: {detector.state}",
                    95,
                    color
                )

                display_text(
                    frame,
                    f"Complete events: "
                    f"{detector.blink_count}",
                    130,
                    (0, 255, 0)
                )

                display_text(
                    frame,
                    f"Rejected events: "
                    f"{detector.rejected_count}",
                    160,
                    (0, 165, 255)
                )

                if last_event is not None:

                    display_text(
                        frame,
                        f"Last duration: "
                        f"{last_event['blink_duration']:.3f}s",
                        195,
                        (255, 255, 255)
                    )

                    display_text(
                        frame,
                        f"Closing: "
                        f"{last_event['closing_time']:.3f}s",
                        225,
                        (255, 255, 255)
                    )

                    display_text(
                        frame,
                        f"Closed: "
                        f"{last_event['closed_eye_time']:.3f}s",
                        255,
                        (255, 255, 255)
                    )

                    display_text(
                        frame,
                        f"Reopening: "
                        f"{last_event['reopening_time']:.3f}s",
                        285,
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

    detector.reset()

    cap.release()
    cv2.destroyAllWindows()

    duration = time.perf_counter() - start_time

    print("\n--- Blink Detection Summary ---")

    print("Total frames:", total_frames)

    print("Valid frames:", valid_frames)

    print(
        "Complete events:",
        detector.blink_count
    )

    print(
        "Rejected events:",
        detector.rejected_count
    )

    print(f"Duration: {duration:.2f} seconds")

    print(
        f"Average FPS: "
        f"{total_frames / max(duration, 0.001):.2f}"
    )

    print(
        f"Measurement coverage: "
        f"{100 * valid_frames / max(total_frames, 1):.2f}%"
    )

    if events:

        print("\n--- Average Event Measurements ---")

        for key in [

            "blink_duration",
            "closing_time",
            "closed_eye_time",
            "reopening_time"

        ]:

            average = np.mean([
                event[key] for event in events
            ])

            print(f"{key}: {average:.4f}s")

    else:

        print("No complete events detected.")

    print("\nEvent CSV saved to:")

    print(csv_path)

    print("Frame CSV saved to:")
    print(frame_csv_path)
    metadata_path.write_text(json.dumps({
        "session_id": session_id,
        "calibration_file": profile_path.name,
        "open_threshold": OPEN_THRESHOLD,
        "closed_threshold": CLOSED_THRESHOLD,
        "max_frame_gap_seconds": MAX_FRAME_GAP,
        "event_file": csv_path.name,
        "frame_file": frame_csv_path.name,
        "total_frames": total_frames,
        "valid_frames": valid_frames,
        "complete_events": detector.blink_count,
        "rejected_events": detector.rejected_count,
        "duration_seconds": duration,
        "measurement_method": "MediaPipe EAR"
    }, indent=2), encoding="utf-8")
    print("Session metadata saved to:")
    print(metadata_path)
    print("Webcam closed successfully!")
#python src/28_baseline_recording.py