
import csv
import json
import time
import math
import hashlib
import importlib
import argparse

from pathlib import Path
from datetime import datetime

from participant_manager import (
    select_participant,
    get_participant_paths
)

PROJECT = Path(__file__).resolve().parent.parent

LANDMARKER_FILE = (
    PROJECT / "models" / "face_landmarker.task"
)

legacy = importlib.import_module(
    "34_corrected_baseline_recording"
)

detector_module = importlib.import_module(
    "50_refined_blink_detector"
)

BlinkDetector = detector_module.BlinkDetector

RIGHT_EYE = legacy.RIGHT_EYE
LEFT_EYE = legacy.LEFT_EYE

EVENT_FIELDS = legacy.EVENT_FIELDS
FRAME_FIELDS = legacy.FRAME_FIELDS
REJECTION_FIELDS = legacy.REJECTION_FIELDS

get_eye_points = legacy.get_eye_points
calculate_ear = legacy.calculate_ear
display_text = legacy.display_text


def read_json(path):

    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def file_hash(path):

    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest()


def prepare_participant():

    participant_id, profile = select_participant()

    paths = get_participant_paths(participant_id)

    participant_dir = Path(
        paths["participant_dir"]
    ).resolve()

    profile_path = Path(
        paths["profile_path"]
    ).resolve()

    expected_dir = (
        PROJECT / "baseline" / "profiles"
        / participant_id
    )

    if participant_dir != expected_dir:
        raise ValueError("Participant path mismatch.")

    if profile_path != participant_dir / "profile.json":
        raise ValueError("Profile path mismatch.")

    if profile["consent_confirmed"] is not True:
        raise ValueError("Participant consent required.")

    if (
        profile["calibration_status"]
        != "EXPERIMENTAL_BASELINE_APPROVED"
        or profile.get("experimental_baseline_approved")
        is not True
    ):
        raise ValueError(
            "Experimental baseline approval required."
        )

    if (
        profile["baseline_status"] != "PENDING"
        or profile["baseline_file"] is not None
    ):
        raise ValueError("Baseline already generated.")

    calibration_reference = Path(
        profile["calibration_file"]
    )

    if calibration_reference.is_absolute():
        raise ValueError("Invalid calibration reference.")

    calibration_path = (
        PROJECT / calibration_reference
    ).resolve()

    if calibration_path.parent != (
        participant_dir / "calibration"
    ):
        raise ValueError("Calibration path mismatch.")

    calibration = read_json(calibration_path)

    if calibration["participant_id"] != participant_id:
        raise ValueError("Calibration ownership mismatch.")

    if (
        calibration["session_id"]
        != profile["calibration_session_id"]
    ):
        raise ValueError("Calibration session mismatch.")

    readiness_reference = Path(
        profile["calibration_readiness_report"]
    )

    if readiness_reference.is_absolute():
        raise ValueError("Invalid readiness reference.")

    readiness_path = (
        PROJECT / readiness_reference
    ).resolve()

    if readiness_path.parent != (
        participant_dir / "controlled_validation"
    ):
        raise ValueError("Readiness path mismatch.")

    if file_hash(readiness_path) != (
        profile["calibration_readiness_sha256"]
    ):
        raise ValueError("Readiness report integrity failed.")

    readiness = read_json(readiness_path)

    if (
        readiness["participant_id"] != participant_id
        or readiness["assessment_status"]
        != "EXPERIMENTAL_READINESS_CANDIDATE"
        or readiness["experimental_checks_passed"]
        is not True
        or readiness["calibration_sha256"]
        != file_hash(calibration_path)
    ):
        raise ValueError("Readiness evidence mismatch.")

    configuration = profile["baseline_configuration"]

    open_threshold = float(
        configuration["open_threshold"]
    )

    closed_threshold = float(
        configuration["closed_threshold"]
    )

    max_gap = float(
        configuration["max_frame_gap_seconds"]
    )

    timeout = float(
        configuration["max_transition_seconds"]
    )

    if not (
        math.isfinite(open_threshold)
        and math.isfinite(closed_threshold)
        and 0 <= closed_threshold < open_threshold
    ):
        raise ValueError("Invalid EAR thresholds.")

    for key in ("open_threshold", "closed_threshold"):

        values = [
            float(configuration[key]),
            float(calibration[key]),
            float(readiness[key]),
            float(profile["calibration_thresholds"][key])
        ]

        if not all(
            math.isclose(
                value,
                values[0],
                rel_tol=0,
                abs_tol=1e-8
            )
            for value in values
        ):
            raise ValueError("Approved threshold mismatch.")

    if (
        configuration["detector_version"] != "2.0"
        or detector_module.DETECTOR_VERSION != "2.0"
        or configuration["measurement_method"]
        != "MediaPipe EAR"
        or max_gap != 0.2
        or timeout != 0.5
    ):
        raise ValueError("Detector configuration mismatch.")

    duration = int(profile["session_duration_seconds"])

    required_sessions = int(profile["required_sessions"])

    minimum_coverage = float(
        profile["minimum_time_coverage_percent"]
    )

    if (
        duration <= 0
        or required_sessions <= 0
        or not 90 <= minimum_coverage <= 100
    ):
        raise ValueError("Invalid baseline requirements.")

    sessions_dir = participant_dir / "sessions"

    if sessions_dir.resolve() != sessions_dir:
        raise ValueError("Invalid session directory.")

    if not sessions_dir.is_dir():
        raise ValueError("Session directory missing.")

    if not LANDMARKER_FILE.is_file():
        raise FileNotFoundError("Face landmarker missing.")

    protected_files = [
        profile_path,
        calibration_path,
        readiness_path
    ]

    return {
        "participant_id": participant_id,
        "participant_dir": participant_dir,
        "profile": profile,
        "sessions_dir": sessions_dir,
        "calibration_path": calibration_path,
        "calibration_id": calibration["session_id"],
        "configuration": configuration["configuration"],
        "open_threshold": open_threshold,
        "closed_threshold": closed_threshold,
        "max_gap": max_gap,
        "timeout": timeout,
        "duration": duration,
        "required_sessions": required_sessions,
        "minimum_coverage": minimum_coverage,
        "protected_hashes": {
            str(path): file_hash(path)
            for path in protected_files
        }
    }


def inspect_sessions(context):

    completed = []
    incomplete = []

    for directory in sorted(
        context["sessions_dir"].iterdir()
    ):

        if not directory.is_dir():
            continue

        if directory.is_symlink():
            raise ValueError("Invalid session directory.")

        metadata_path = directory / "session_metadata.json"

        if not metadata_path.is_file():

            incomplete.append(directory.name)
            continue

        metadata = read_json(metadata_path)

        if (
            metadata["participant_id"]
            != context["participant_id"]
            or metadata["session_id"] != directory.name
        ):
            raise ValueError("Session ownership mismatch.")

        if metadata.get("recording_type") != (
            "PERSONALIZED_BASELINE"
        ):
            raise ValueError("Unexpected session type.")

        if (
            metadata.get("recording_status") == "COMPLETED"
            and metadata.get("preliminary_quality_passed")
            is True
        ):

            completed.append(directory.name)

        else:

            incomplete.append(directory.name)

    return completed, incomplete


def protected_files_unchanged(context):

    return all(
        file_hash(Path(path)) == original_hash
        for path, original_hash
        in context["protected_hashes"].items()
    )


def preflight(context):

    import cv2
    import mediapipe
    import numpy

    from mediapipe.tasks import python
    from mediapipe.tasks.python import vision

    tests, _, _ = detector_module.run_tests()

    passed = sum(
        test["passed"] for test in tests
    )

    if not tests or passed != len(tests):
        raise RuntimeError("Detector functional tests failed.")

    completed, incomplete = inspect_sessions(context)

    print("\n===== BASELINE RECORDING PREFLIGHT =====")

    print("Participant:", context["participant_id"])
    print("Experimental approval: PASS")
    print("Calibration integrity: PASS")
    print("Readiness integrity: PASS")
    print("Open threshold:", context["open_threshold"])
    print("Closed threshold:", context["closed_threshold"])
    print("Detector version:", detector_module.DETECTOR_VERSION)

    print(
        "Detector functional tests:",
        f"{passed}/{len(tests)}"
    )

    print("OpenCV:", cv2.__version__)
    print("MediaPipe:", mediapipe.__version__)
    print("NumPy:", numpy.__version__)

    print("Required sessions:", context["required_sessions"])
    print("Recorded quality candidates:", len(completed))
    print("Incomplete or failed recordings:", len(incomplete))
    print("Accepted sessions:", context["profile"]["completed_sessions"])
    print("Session duration:", context["duration"])
    print("Minimum time coverage:", context["minimum_coverage"])

    if not protected_files_unchanged(context):
        raise RuntimeError("Protected files changed.")

    print("Protected files unchanged: True")
    print("PREFLIGHT PASSED")

    return completed


def record_session(context, session_number, camera_index):

    import cv2
    import mediapipe as mp
    import numpy as np

    from mediapipe.tasks import python
    from mediapipe.tasks.python import vision

    session_id = datetime.now().strftime(
        "%Y%m%d_%H%M%S_%f"
    )

    session_dir = context["sessions_dir"] / session_id

    session_dir.mkdir(exist_ok=False)

    event_path = session_dir / "blink_events.csv"
    frame_path = session_dir / "synchronized_frames.csv"
    rejection_path = session_dir / "rejected_events.csv"
    metadata_path = session_dir / "session_metadata.json"

    duration = context["duration"]
    max_gap = context["max_gap"]

    detector = BlinkDetector(
        context["open_threshold"],
        context["closed_threshold"],
        max_frame_gap=max_gap,
        max_transition_time=context["timeout"]
    )

    options = vision.FaceLandmarkerOptions(
        base_options=python.BaseOptions(
            model_asset_path=str(LANDMARKER_FILE)
        ),
        running_mode=vision.RunningMode.VIDEO,
        num_faces=2,
        min_face_detection_confidence=0.5,
        min_face_presence_confidence=0.5,
        min_tracking_confidence=0.5
    )

    cap = cv2.VideoCapture(
        camera_index,
        cv2.CAP_DSHOW
    )

    total_frames = 0
    valid_frames = 0
    duplicate_pairs = 0
    comparable_pairs = 0
    changed_pairs = 0
    large_gaps = 0

    valid_observation_time = 0.0

    previous_hash = None
    previous_time = None
    previous_valid = False
    previous_timestamp_ms = -1

    events = []

    start_time = None
    recording_duration = 0.0

    actual_backend = None
    actual_width = 0
    actual_height = 0
    reported_fps = 0.0

    stop_reason = "INTERRUPTED"
    recording_error = None

    window_name = "Personalized Baseline Recording"

    try:

        if not cap.isOpened():
            raise RuntimeError("Webcam could not be opened.")

        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        cap.set(cv2.CAP_PROP_FPS, 30)

        actual_backend = cap.getBackendName()

        actual_width = int(
            cap.get(cv2.CAP_PROP_FRAME_WIDTH)
        )

        actual_height = int(
            cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
        )

        reported_fps = float(
            cap.get(cv2.CAP_PROP_FPS)
        )

        print("\nWarming up webcam...")

        warmup_start = time.perf_counter()

        while time.perf_counter() - warmup_start < 3:

            ret, _ = cap.read()

            if not ret:
                raise RuntimeError("Camera warm-up failed.")

        with (
            event_path.open(
                "x", newline="", encoding="utf-8"
            ) as event_handle,

            frame_path.open(
                "x", newline="", encoding="utf-8"
            ) as frame_handle,

            rejection_path.open(
                "x", newline="", encoding="utf-8"
            ) as rejection_handle
        ):

            event_writer = csv.DictWriter(
                event_handle,
                fieldnames=EVENT_FIELDS
            )

            frame_writer = csv.DictWriter(
                frame_handle,
                fieldnames=FRAME_FIELDS
            )

            rejection_writer = csv.DictWriter(
                rejection_handle,
                fieldnames=REJECTION_FIELDS
            )

            event_writer.writeheader()
            frame_writer.writeheader()
            rejection_writer.writeheader()

            with vision.FaceLandmarker.create_from_options(
                options
            ) as landmarker:

                cv2.namedWindow(window_name)

                print("\nBaseline recording started.")
                print("Participant:", context["participant_id"])
                print("Session candidate:", session_number)
                print("Duration:", duration, "seconds")
                print("Blink naturally. Q or ESC cancels.")

                start_time = time.perf_counter()

                try:

                    while True:

                        elapsed = (
                            time.perf_counter() - start_time
                        )

                        if elapsed >= duration:

                            stop_reason = "TARGET_DURATION_REACHED"
                            break

                        ret, frame = cap.read()

                        elapsed = (
                            time.perf_counter() - start_time
                        )

                        if not ret:

                            stop_reason = "CAMERA_READ_FAILED"
                            break

                        if elapsed >= duration:

                            stop_reason = "TARGET_DURATION_REACHED"
                            break

                        total_frames += 1

                        current_hash = hashlib.sha256(
                            frame.tobytes()
                        ).digest()

                        duplicate = False

                        if previous_hash is not None:

                            comparable_pairs += 1

                            if current_hash == previous_hash:

                                duplicate = True
                                duplicate_pairs += 1

                            else:

                                changed_pairs += 1

                        previous_hash = current_hash

                        timestamp_ms = max(
                            int(elapsed * 1000),
                            previous_timestamp_ms + 1
                        )

                        previous_timestamp_ms = timestamp_ms

                        right_ear = None
                        left_ear = None
                        average_ear = None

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

                        face_count = len(
                            result.face_landmarks
                        )

                        if face_count > 1:

                            status = "Multiple faces detected"

                        elif face_count == 1:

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

                            status = "Invalid eye measurement"

                            if (
                                right_ear is not None
                                and left_ear is not None
                            ):

                                average_ear = (
                                    right_ear + left_ear
                                ) / 2.0

                                status = "Eye tracking active"

                        # Repeated images are not fresh measurements.

                        if duplicate:

                            average_ear = None
                            status = "Duplicate camera image"

                        valid = average_ear is not None

                        if valid:
                            valid_frames += 1

                        if previous_time is not None:

                            gap = elapsed - previous_time

                            if gap > max_gap:

                                large_gaps += 1

                            elif (
                                gap > 0
                                and valid
                                and previous_valid
                            ):

                                valid_observation_time += gap

                        previous_time = elapsed
                        previous_valid = valid

                        previous_state = detector.state

                        reasons_before = (
                            detector.rejection_reasons.copy()
                        )

                        event = detector.update(
                            average_ear,
                            elapsed
                        )

                        new_reasons = (
                            detector.rejection_reasons
                            - reasons_before
                        )

                        for reason, count in new_reasons.items():

                            rejection_writer.writerow({
                                "frame_number": total_frames,
                                "timestamp_seconds": round(elapsed, 6),
                                "reason": reason,
                                "count": count
                            })

                        frame_writer.writerow({
                            "session_id": session_id,
                            "frame_number": total_frames,
                            "timestamp_seconds": round(elapsed, 6),
                            "face_count": face_count,
                            "valid_measurement": int(valid),
                            "right_ear": right_ear,
                            "left_ear": left_ear,
                            "average_ear": average_ear,
                            "previous_state": previous_state,
                            "current_state": detector.state,
                            "state_changed": int(
                                previous_state != detector.state
                            ),
                            "status": status,
                            "event_id": (
                                event["event_id"] if event else ""
                            ),
                            "duplicate_image": int(duplicate),
                            "rejection_reason": "|".join(
                                new_reasons.keys()
                            )
                        })

                        if event is not None:

                            events.append(event)

                            event_writer.writerow({
                                key: round(value, 6)
                                if isinstance(value, float)
                                else value
                                for key, value in event.items()
                            })

                            event_handle.flush()

                        if total_frames % 30 == 0:

                            frame_handle.flush()
                            rejection_handle.flush()

                        color = (
                            (0, 255, 0)
                            if valid
                            else (0, 165, 255)
                        )

                        if valid:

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
                            f"Participant: {context['participant_id']}",
                            25,
                            color
                        )

                        display_text(
                            frame,
                            f"Baseline session: {session_number}",
                            50,
                            (255, 255, 255)
                        )

                        display_text(
                            frame,
                            status,
                            75,
                            color
                        )

                        display_text(
                            frame,
                            f"State: {detector.state}",
                            100,
                            color
                        )

                        display_text(
                            frame,
                            f"Events: {detector.blink_count}",
                            125,
                            (255, 255, 255)
                        )

                        display_text(
                            frame,
                            f"Rejected: {detector.rejected_count}",
                            150,
                            (0, 165, 255)
                        )

                        if valid:

                            display_text(
                                frame,
                                f"EAR: {average_ear:.4f}",
                                175,
                                color
                            )

                        remaining = max(
                            0,
                            duration - elapsed
                        )

                        display_text(
                            frame,
                            f"Remaining: {remaining:.1f}s",
                            frame.shape[0] - 40,
                            (255, 255, 255)
                        )

                        display_text(
                            frame,
                            "Blink naturally | Q / ESC: cancel",
                            frame.shape[0] - 15,
                            (255, 255, 255)
                        )

                        cv2.imshow(window_name, frame)

                        key = cv2.waitKey(1) & 0xFF

                        if key in (ord("q"), ord("Q"), 27):

                            stop_reason = "USER_STOPPED"
                            break

                        try:

                            visible = cv2.getWindowProperty(
                                window_name,
                                cv2.WND_PROP_VISIBLE
                            )

                            if visible < 1:

                                stop_reason = "WINDOW_CLOSED"
                                break

                        except cv2.error:

                            stop_reason = "WINDOW_CLOSED"
                            break

                finally:

                    recording_duration = (
                        time.perf_counter() - start_time
                    )

                    reasons_before = (
                        detector.rejection_reasons.copy()
                    )

                    detector.reset("SESSION_ENDED")

                    final_reasons = (
                        detector.rejection_reasons
                        - reasons_before
                    )

                    for reason, count in final_reasons.items():

                        rejection_writer.writerow({
                            "frame_number": total_frames,
                            "timestamp_seconds": round(
                                recording_duration, 6
                            ),
                            "reason": reason,
                            "count": count
                        })

    except KeyboardInterrupt:

        stop_reason = "KEYBOARD_INTERRUPT"

    except Exception as error:

        stop_reason = "RECORDING_ERROR"
        recording_error = str(error)

    finally:

        cap.release()

        try:
            cv2.destroyAllWindows()
        except cv2.error:
            pass

    frame_coverage = (
        100 * valid_frames / max(total_frames, 1)
    )

    time_coverage = (
        100 * valid_observation_time / duration
    )

    duplicate_percent = (
        100 * duplicate_pairs / max(comparable_pairs, 1)
    )

    short_closures = sum(
        event["closed_eye_time"] < 0.5
        for event in events
    )

    extended_closures = sum(
        0.5 <= event["closed_eye_time"] < 1.0
        for event in events
    )

    prolonged_closures = sum(
        event["closed_eye_time"] >= 1.0
        for event in events
    )

    attempts = (
        detector.blink_count + detector.rejected_count
    )

    rejection_percent = (
        100 * detector.rejected_count / attempts
        if attempts else None
    )

    integrity_passed = protected_files_unchanged(
        context
    )

    recording_completed = (
        stop_reason == "TARGET_DURATION_REACHED"
        and recording_duration >= duration
        and recording_error is None
    )

    quality_checks = {
        "target_duration_reached": recording_completed,

        "minimum_time_coverage": (
            time_coverage >= context["minimum_coverage"]
        ),

        "minimum_frame_coverage": (
            frame_coverage >= context["minimum_coverage"]
        ),

        "camera_resolution": (
            actual_width == 640
            and actual_height == 480
        ),

        "camera_backend": (
            actual_backend == "DSHOW"
        ),

        "changing_camera_images": (
            changed_pairs > 0
        ),

        "complete_event_evidence": (
            len(events) > 0
            and len(events) == detector.blink_count
        ),

        "recording_files_present": all(
            path.is_file()
            for path in (
                event_path,
                frame_path,
                rejection_path
            )
        ),

        "protected_files_unchanged": integrity_passed
    }

    preliminary_quality_passed = all(
        quality_checks.values()
    )

    metadata = {
        "participant_id": context["participant_id"],
        "session_id": session_id,
        "created_at": datetime.now().isoformat(),
        "recording_type": "PERSONALIZED_BASELINE",
        "recording_status": (
            "COMPLETED"
            if recording_completed
            else "INCOMPLETE"
        ),
        "baseline_session_number": session_number,
        "calibration_session_id": context["calibration_id"],
        "calibration_file": str(
            context["calibration_path"].relative_to(PROJECT)
        ),
        "calibration_sha256": file_hash(
            context["calibration_path"]
        ),
        "configuration": context["configuration"],
        "open_threshold": context["open_threshold"],
        "closed_threshold": context["closed_threshold"],
        "max_transition_seconds": context["timeout"],
        "max_frame_gap_seconds": max_gap,
        "target_duration_seconds": duration,
        "duration_seconds": recording_duration,
        "stop_reason": stop_reason,
        "recording_error": recording_error,
        "camera_backend": actual_backend,
        "camera_resolution": [
            actual_width,
            actual_height
        ],
        "camera_reported_fps": (
            reported_fps
            if math.isfinite(reported_fps)
            else None
        ),
        "average_processing_fps": (
            total_frames / max(recording_duration, 0.001)
        ),
        "total_frames": total_frames,
        "valid_frames": valid_frames,
        "frame_coverage_percent": frame_coverage,
        "valid_observation_seconds": valid_observation_time,
        "time_coverage_percent": time_coverage,
        "minimum_time_coverage_percent": (
            context["minimum_coverage"]
        ),
        "large_frame_gaps": large_gaps,
        "comparable_image_pairs": comparable_pairs,
        "duplicate_image_pairs": duplicate_pairs,
        "changed_image_pairs": changed_pairs,
        "duplicate_image_percent": duplicate_percent,
        "complete_events": len(events),
        "rejected_events": detector.rejected_count,
        "rejection_percent": rejection_percent,
        "rejection_reasons": dict(
            detector.rejection_reasons
        ),
        "recovered_reopenings": detector.recovered_reopenings,
        "short_closure_candidates": short_closures,
        "extended_closures": extended_closures,
        "prolonged_closures": prolonged_closures,
        "event_file": event_path.name,
        "frame_file": frame_path.name,
        "rejection_file": rejection_path.name,
        "measurement_method": "MediaPipe EAR",
        "detector_version": detector_module.DETECTOR_VERSION,
        "detector_source": "50_refined_blink_detector",
        "preliminary_quality_checks": quality_checks,
        "preliminary_quality_passed": preliminary_quality_passed,
        "quality_verification_status": "PENDING",
        "baseline_eligible": False,
        "baseline_accepted": False,
        "protected_files_unchanged": integrity_passed,
        "profile_updated": False,
        "clinical_validation": False,
        "detection_accuracy_established": False
    }

    with metadata_path.open(
        "x", encoding="utf-8"
    ) as file:

        json.dump(
            metadata,
            file,
            indent=4,
            allow_nan=False
        )

    print("\n===== BASELINE RECORDING SUMMARY =====")

    print("Participant:", context["participant_id"])
    print("Session:", session_id)
    print("Recording status:", metadata["recording_status"])
    print("Duration:", round(recording_duration, 2))
    print("Total frames:", total_frames)
    print("Valid frames:", valid_frames)
    print("Frame coverage:", round(frame_coverage, 2))
    print("Time coverage:", round(time_coverage, 2))
    print("Duplicate images:", round(duplicate_percent, 2))
    print("Complete events:", len(events))
    print("Rejected events:", detector.rejected_count)
    print("Recovered reopenings:", detector.recovered_reopenings)

    print("\n--- PRELIMINARY QUALITY CHECKS ---")

    for name, passed in quality_checks.items():

        print(
            name,
            ":",
            "PASS" if passed else "FAIL"
        )

    print(
        "Quality checks:",
        f"{sum(quality_checks.values())}/{len(quality_checks)}"
    )

    print("Preliminary quality passed:", preliminary_quality_passed)
    print("Protected files unchanged:", integrity_passed)
    print("Baseline accepted: False")
    print("Profile updated: False")
    print("Metadata:", metadata_path)

    if recording_error:
        print("Recording error:", recording_error)

    print("======================================")

    return preliminary_quality_passed


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--mode",
        choices=["preflight", "record"],
        default="preflight"
    )

    parser.add_argument(
        "--camera",
        type=int,
        default=0
    )

    args = parser.parse_args()

    context = prepare_participant()

    completed = preflight(context)

    if args.mode == "preflight":

        print("\nWebcam opened: False")
        print("Recording performed: False")
        print("Profile updated: False")

        return

    if len(completed) >= context["required_sessions"]:

        print("\nRequired recording candidates already collected.")
        print("Proceed to baseline quality validation.")

        return

    print("\n--- BASELINE RECORDING INSTRUCTIONS ---")

    print("Sit comfortably in front of the webcam.")
    print("Ensure normal lighting and only one visible face.")
    print("Remain naturally alert and blink normally.")
    print("Do not deliberately change your blinking pattern.")
    print("Do not perform this experiment while driving.")
    print("Stop immediately if uncomfortable.")

    confirmation = input(
        "\nIs the selected participant present, "
        "alert and willing to participate? Type YES: "
    ).strip()

    if confirmation != "YES":

        print("Recording cancelled.")
        return

    if not protected_files_unchanged(context):
        raise RuntimeError("Protected files changed.")

    passed = record_session(
        context,
        len(completed) + 1,
        args.camera
    )

    if not passed:
        raise SystemExit(1)


if __name__ == "__main__":

    try:

        main()

    except (
        ValueError,
        OSError,
        KeyError,
        TypeError,
        RuntimeError
    ) as error:

        print("\nERROR:", error)
        raise SystemExit(1)

    except KeyboardInterrupt:

        print("\nOperation cancelled.")
        raise SystemExit(1)
