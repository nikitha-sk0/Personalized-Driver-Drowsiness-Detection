
import importlib
import csv
import json
import math
import hashlib

from pathlib import Path
from datetime import datetime
from collections import Counter, deque


# ==========================================================
# 1. PROJECT CONFIGURATION
# ==========================================================

PROJECT = Path(__file__).resolve().parents[1]

LOGS = PROJECT / "logs" / "Final_V2"
RESULTS = PROJECT / "results" / "Final_V2"

PARTICIPANT_ID = "P001"

v2 = importlib.import_module(
    "44_refined_decision_engine"
)

v3 = importlib.import_module(
    "57_recovery_aware_decision_engine"
)

loader = importlib.import_module(
    "54_refined_baseline_loading"
)

RECENT_WINDOW = v3.RECENT_WINDOW_SECONDS

SESSIONS = [

    {
        "name": "Natural alert behaviour",
        "session_id": "20261210_162852_931420",
        "expected_v2_statistical_alerts": 0,
        "expected_v3_statistical_alerts": 0,
        "expected_immediate_episodes": 0
    },

    {
        "name": "Complete integrated demonstration",
        "session_id": "20261210_164159_827027",
        "expected_v2_statistical_alerts": 4,
        "expected_v3_statistical_alerts": 0,
        "expected_immediate_episodes": 1
    },

    {
        "name": "Controlled prolonged closures",
        "session_id": "20261210_161817_903737",
        "expected_v2_statistical_alerts": 0,
        "expected_v3_statistical_alerts": 0,
        "expected_immediate_episodes": 4
    },

    {
        "name": "Missing face and recovery",
        "session_id": "20261210_162357_388961",
        "expected_v2_statistical_alerts": 0,
        "expected_v3_statistical_alerts": 0,
        "expected_immediate_episodes": 2
    }

]

PROFILE_DIR = (
    PROJECT / "baseline" / "profiles"
    / PARTICIPANT_ID
)

PROTECTED_FILES = [

    PROFILE_DIR / "profile.json",

    PROFILE_DIR / "personalized_baseline.json",

    PROFILE_DIR / "personalized_baseline_v2.json",

    PROJECT / "src" / "42_decision_engine.py",

    PROJECT / "src" / "44_refined_decision_engine.py",

    PROJECT / "src" / "55_refined_realtime_audio_monitoring.py",

    PROJECT / "src" / "57_recovery_aware_decision_engine.py"

]


# ==========================================================
# 2. FILE UTILITIES
# ==========================================================

def calculate_hash(path):

    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest()


def load_jsonl(path):

    records = []

    with path.open("r", encoding="utf-8") as file:

        for line in file:

            if line.strip():

                records.append(json.loads(line))

    return records


def load_frames(path):

    with path.open(
        "r",
        encoding="utf-8",
        newline=""
    ) as file:

        return list(csv.DictReader(file))


def session_paths(session_id):

    return {

        "frames": LOGS / (
            f"live_monitoring_frames_{session_id}.csv"
        ),

        "events": LOGS / (
            f"live_monitoring_events_{session_id}.jsonl"
        ),

        "statistics": RESULTS / (
            f"live_monitoring_statistics_{session_id}.jsonl"
        ),

        "decisions": LOGS / (
            f"live_monitoring_decisions_{session_id}.jsonl"
        ),

        "summary": RESULTS / (
            f"live_monitoring_summary_{session_id}.json"
        )

    }


def capture_hashes():

    files = list(PROTECTED_FILES)

    for session in SESSIONS:

        files.extend(

            session_paths(
                session["session_id"]
            ).values()

        )

    hashes = {}

    for path in files:

        if not path.is_file():

            raise FileNotFoundError(
                f"Required file missing: {path}"
            )

        hashes[str(path)] = calculate_hash(path)

    return hashes


# ==========================================================
# 3. FRAME VALIDATION
# ==========================================================

def parse_frame(row):

    timestamp = float(
        row["timestamp_seconds"]
    )

    if not math.isfinite(timestamp):

        raise ValueError(
            "Invalid frame timestamp"
        )

    valid = (

        str(row["valid_measurement"]).lower()
        in {"1", "true"}

        and int(row["face_count"]) == 1

        and str(
            row.get("duplicate_image", "0")
        ).lower() in {"0", "false"}

    )

    ear = None

    if valid:

        try:

            ear = float(row["average_ear"])

            valid = (

                math.isfinite(ear)

                and ear >= 0

            )

        except (ValueError, TypeError):

            valid = False

    if not valid:

        ear = None

    state = row["eye_state"]

    known_state = state in {

        "OPEN",

        "CLOSING",

        "CLOSED",

        "REOPENING"

    }

    return {

        "timestamp": timestamp,

        "valid": valid,

        "ear": ear,

        "known_state": known_state,

        "saved_status": row["final_status"],

        "saved_reason": row["decision_reason"]

    }


# ==========================================================
# 4. RECENT WINDOW COVERAGE
# ==========================================================

class RecentCoverage:

    def __init__(
        self,
        duration,
        max_frame_gap
    ):

        self.duration = duration

        self.max_frame_gap = max_frame_gap

        self.frames = deque()

    def add_frame(self, frame):

        timestamp = frame["timestamp"]

        if self.frames:

            if timestamp <= self.frames[-1]["timestamp"]:

                raise ValueError(
                    "Frame timestamps must increase"
                )

        self.frames.append(frame)

        cutoff = timestamp - self.duration

        # Retain one preceding frame for interval clipping.

        while (

            len(self.frames) >= 2

            and self.frames[1]["timestamp"] <= cutoff

        ):

            self.frames.popleft()

    def calculate(self, timestamp):

        start = timestamp - self.duration

        valid_seconds = 0.0

        known_seconds = 0.0

        frames = list(self.frames)

        for previous, current in zip(

            frames,

            frames[1:]

        ):

            left = previous["timestamp"]

            right = current["timestamp"]

            gap = right - left

            if not 0 < gap <= self.max_frame_gap:

                continue

            if not (

                previous["valid"]

                and current["valid"]

            ):

                continue

            overlap = max(

                0.0,

                min(right, timestamp)

                - max(left, start)

            )

            valid_seconds += overlap

            if previous["known_state"]:

                known_seconds += overlap

        valid_percent = min(

            100.0,

            valid_seconds / self.duration * 100

        )

        known_percent = min(

            100.0,

            known_seconds / self.duration * 100

        )

        return {

            "valid_seconds": valid_seconds,

            "known_seconds": known_seconds,

            "valid_coverage_percent": valid_percent,

            "known_coverage_percent": known_percent,

            "effective_coverage_percent": min(

                valid_percent,

                known_percent

            )

        }


# ==========================================================
# 5. ALERT EPISODE TRACKING
# ==========================================================

class EpisodeTracker:

    def __init__(self):

        self.episodes = []

        self.active = None

    def update(self, decision, timestamp):

        is_alert = (

            decision["final_status"] == "ALERT"

        )

        reason = decision["reason"]

        if self.active is not None:

            if (

                not is_alert

                or self.active["reason"] != reason

            ):

                self.close(timestamp)

        if is_alert and self.active is None:

            self.active = {

                "start_time": timestamp,

                "reason": reason

            }

    def close(self, timestamp):

        if self.active is None:

            return

        self.active["end_time"] = timestamp

        self.active["duration_seconds"] = (

            timestamp - self.active["start_time"]

        )

        self.episodes.append(self.active)

        self.active = None


# ==========================================================
# 6. SESSION REPLAY
# ==========================================================

def replay_session(session, baseline):

    session_id = session["session_id"]

    paths = session_paths(session_id)

    raw_frames = load_frames(paths["frames"])

    events = load_jsonl(paths["events"])

    statistics = load_jsonl(paths["statistics"])

    with paths["summary"].open(
        "r",
        encoding="utf-8"
    ) as file:

        summary = json.load(file)

    if summary["participant_id"] != PARTICIPANT_ID:

        raise ValueError(
            "Participant mismatch"
        )

    if not raw_frames:

        raise ValueError("No recorded frames")

    if len(raw_frames) != summary["total_frames"]:

        raise ValueError("Recorded frame count mismatch")

    config = baseline["configuration"]

    closed_threshold = float(

        config["closed_threshold"]

    )

    max_frame_gap = float(

        config["max_frame_gap_seconds"]

    )

    engine_v2 = v2.DecisionEngine()

    engine_v3 = v3.DecisionEngine()

    closure_monitor = v3.ContinuousClosureMonitor(

        closed_threshold=closed_threshold,

        max_frame_gap=max_frame_gap

    )

    recent_coverage = RecentCoverage(

        duration=RECENT_WINDOW,

        max_frame_gap=max_frame_gap

    )

    tracker_v2 = EpisodeTracker()

    tracker_v3 = EpisodeTracker()

    counts_v2 = Counter()

    counts_v3 = Counter()

    updates = []

    update_index = 0

    v2_statistical_matches = 0

    v2_frame_matches = 0

    v2_reason_matches = 0

    immediate_mismatches = 0

    invalid_measurement_alerts_v3 = 0

    previous_timestamp = -1.0

    for raw_frame in raw_frames:

        frame = parse_frame(raw_frame)

        timestamp = frame["timestamp"]

        # Restore the original full-precision timestamp
        # when this frame corresponds to a statistical update.

        if update_index < len(statistics):

            original_update_time = float(
                statistics[update_index]["timestamp_seconds"]
            )

            timestamp_difference = abs(
                timestamp - original_update_time
            )

            if timestamp_difference <= 0.000001:

                timestamp = original_update_time

                frame["timestamp"] = original_update_time


        if timestamp <= previous_timestamp:

            raise ValueError(

                "Non-increasing frame timestamp"

            )

        previous_timestamp = timestamp

        recent_coverage.add_frame(frame)

        closure_result = closure_monitor.update(

            timestamp=timestamp,

            ear=frame["ear"],

            valid_measurement=frame["valid"]

        )

        # Process saved statistical comparisons at their
        # original frame times. Do not use future events.

        while update_index < len(statistics):

            record = statistics[update_index]

            update_time = float(

                record["timestamp_seconds"]

            )

            if update_time > timestamp + 0.000001:

                break

            if abs(update_time - timestamp) > 0.00001:

                raise ValueError(

                    "Statistical update does not match "
                    "a recorded frame timestamp"

                )

            comparison = record["comparison"]

            old_result = engine_v2.update_statistics(

                comparison,

                update_time

            )

            coverage = recent_coverage.calculate(

                update_time

            )

            recent = v3.calculate_recent_evidence(

                events=events,

                timestamp=update_time,

                recent_coverage_percent=coverage[
                    "effective_coverage_percent"
                ],

                baseline_statistics=baseline[
                    "statistics"
                ]

            )

            new_result = engine_v3.update_statistics(

                comparison,

                update_time,

                recent_evidence=recent

            )

            saved_status = record[

                "statistical_decision"

            ]["status"]

            if old_result["status"] == saved_status:

                v2_statistical_matches += 1

            updates.append({

                "timestamp_seconds": update_time,

                "saved_v2_status": saved_status,

                "replayed_v2_status":
                    old_result["status"],

                "replayed_v3_status":
                    new_result["status"],

                "v2_persistence":
                    old_result[
                        "consecutive_high_updates"
                    ],

                "v3_persistence":
                    new_result[
                        "consecutive_high_updates"
                    ],

                "recent_coverage": coverage,

                "recent_evidence": recent,

                "v3_qualifies_for_alert":
                    new_result.get(
                        "qualifies_for_statistical_alert",
                        False
                    )

            })

            update_index += 1

        final_v2 = engine_v2.final_decision(

            closure_result,

            timestamp

        )

        final_v3 = engine_v3.final_decision(

            closure_result,

            timestamp

        )

        counts_v2[final_v2["final_status"]] += 1

        counts_v3[final_v3["final_status"]] += 1

        tracker_v2.update(

            final_v2,

            timestamp

        )

        tracker_v3.update(

            final_v3,

            timestamp

        )

        if (

            final_v2["final_status"]

            == frame["saved_status"]

        ):

            v2_frame_matches += 1

        if (

            final_v2["reason"]

            == frame["saved_reason"]

        ):

            v2_reason_matches += 1

        immediate_v2 = (

            final_v2["reason"]

            == "SUSTAINED_EYE_CLOSURE"

        )

        immediate_v3 = (

            final_v3["reason"]

            == "SUSTAINED_EYE_CLOSURE"

        )

        if immediate_v2 != immediate_v3:

            immediate_mismatches += 1

        if (

            not frame["valid"]

            and final_v3["final_status"] == "ALERT"

        ):

            invalid_measurement_alerts_v3 += 1

    tracker_v2.close(previous_timestamp)

    tracker_v3.close(previous_timestamp)

    if update_index != len(statistics):

        raise AssertionError(

            "Not all statistical updates were replayed"

        )

    v2_statistical_alerts = sum(

        update["replayed_v2_status"] == "ALERT"

        for update in updates

    )

    v3_statistical_alerts = sum(

        update["replayed_v3_status"] == "ALERT"

        for update in updates

    )

    v2_immediate_episodes = sum(

        episode["reason"] == "SUSTAINED_EYE_CLOSURE"

        for episode in tracker_v2.episodes

    )

    v3_immediate_episodes = sum(

        episode["reason"] == "SUSTAINED_EYE_CLOSURE"

        for episode in tracker_v3.episodes

    )

    checks = {

        "All saved statistical decisions reproduced":

            v2_statistical_matches == len(statistics),

        "All saved frame statuses reproduced":

            v2_frame_matches == len(raw_frames),

        "All saved frame reasons reproduced":

            v2_reason_matches == len(raw_frames),

        "Expected V2 statistical alert count":

            v2_statistical_alerts

            == session[
                "expected_v2_statistical_alerts"
            ],

        "Expected V3 statistical alert count":

            v3_statistical_alerts

            == session[
                "expected_v3_statistical_alerts"
            ],

        "Immediate alert frames preserved":

            immediate_mismatches == 0,

        "Immediate alert episode count preserved":

            v2_immediate_episodes

            == v3_immediate_episodes

            == session[
                "expected_immediate_episodes"
            ],

        "No alerts on invalid measurements":

            invalid_measurement_alerts_v3 == 0

    }

    return {

        "name": session["name"],

        "session_id": session_id,

        "total_frames": len(raw_frames),

        "completed_events": len(events),

        "statistical_updates": len(statistics),

        "v2_statistical_matches":
            v2_statistical_matches,

        "v2_frame_matches":
            v2_frame_matches,

        "v2_reason_matches":
            v2_reason_matches,

        "v2_statistical_alert_updates":
            v2_statistical_alerts,

        "v3_statistical_alert_updates":
            v3_statistical_alerts,

        "v2_immediate_alert_episodes":
            v2_immediate_episodes,

        "v3_immediate_alert_episodes":
            v3_immediate_episodes,

        "v2_status_frame_counts":
            dict(counts_v2),

        "v3_status_frame_counts":
            dict(counts_v3),

        "v2_alert_episodes":
            tracker_v2.episodes,

        "v3_alert_episodes":
            tracker_v3.episodes,

        "immediate_alert_frame_mismatches":
            immediate_mismatches,

        "invalid_measurement_alerts_v3":
            invalid_measurement_alerts_v3,

        "update_results": updates,

        "checks": checks,

        "all_checks_passed":
            all(checks.values())

    }


# ==========================================================
# 7. DISPLAY SESSION RESULTS
# ==========================================================

def display_session(result):

    print("\n" + "=" * 75)

    print(result["name"].upper())

    print("=" * 75)

    print(

        f"Session: {result['session_id']}"

    )

    print(

        f"Frames: {result['total_frames']}"

    )

    print(

        f"Completed events: "
        f"{result['completed_events']}"

    )

    print(

        f"Statistical updates: "
        f"{result['statistical_updates']}"

    )

    print(

        f"V2 frame reproduction: "
        f"{result['v2_frame_matches']}"
        f"/{result['total_frames']}"

    )

    print("\nSTATISTICAL ALERT UPDATES")

    print(

        f"V2: "
        f"{result['v2_statistical_alert_updates']}"

    )

    print(

        f"V3: "
        f"{result['v3_statistical_alert_updates']}"

    )

    print("\nIMMEDIATE ALERT EPISODES")

    print(

        f"V2: "
        f"{result['v2_immediate_alert_episodes']}"

    )

    print(

        f"V3: "
        f"{result['v3_immediate_alert_episodes']}"

    )

    if result["update_results"]:

        print("\nSTATISTICAL UPDATE COMPARISON")

        print("-" * 85)

        print(

            f"{'Time':>8}"

            f"{'V2':>12}"

            f"{'V3':>12}"

            f"{'Coverage':>12}"

            f"{'Long':>8}"

            f"{'Short':>8}"

            f"{'Counter':>10}"

        )

        for update in result["update_results"]:

            evidence = update["recent_evidence"]

            coverage = update["recent_coverage"][

                "effective_coverage_percent"

            ]

            print(

                f"{update['timestamp_seconds']:>8.2f}"

                f"{update['replayed_v2_status']:>12}"

                f"{update['replayed_v3_status']:>12}"

                f"{coverage:>11.2f}%"

                f"{evidence['recent_prolonged_closure_count']:>8}"

                f"{evidence['recent_short_blink_count']:>8}"

                f"{update['v3_persistence']:>10}"

            )

    print("\nVERIFICATION CHECKS")

    for name, passed in result["checks"].items():

        status = "PASS" if passed else "FAIL"

        print(f"[{status}] {name}")


# ==========================================================
# 8. CSV REPORT
# ==========================================================

def save_csv(path, results):

    fields = [

        "session_name",

        "session_id",

        "total_frames",

        "statistical_updates",

        "v2_statistical_alert_updates",

        "v3_statistical_alert_updates",

        "v2_immediate_alert_episodes",

        "v3_immediate_alert_episodes",

        "all_checks_passed"

    ]

    with path.open(

        "w",

        encoding="utf-8",

        newline=""

    ) as file:

        writer = csv.DictWriter(

            file,

            fieldnames=fields

        )

        writer.writeheader()

        for result in results:

            row = {

                field: result[field]

                for field in fields

                if field in result

            }

            row["session_name"] = result["name"]

            writer.writerow(row)


# ==========================================================
# 9. MAIN PROGRAM
# ==========================================================

def main():

    print("=" * 75)

    print(

        "STAGE 18.7.4.2 - "

        "RECOVERY-AWARE OFFLINE REPLAY"

    )

    print("=" * 75)

    print(f"Participant: {PARTICIPANT_ID}")

    print("Baseline version: 2.0")

    print("Decision engines: V2 versus V3")

    print("Mode: OFFLINE REPLAY")

    print(f"Recording sessions: {len(SESSIONS)}")

    original_hashes = capture_hashes()

    print(

        f"[PASS] {len(original_hashes)} "

        f"protected input files verified"

    )

    baseline = loader.load_personalized_baseline(

        participant_id=PARTICIPANT_ID,

        verbose=False

    )

    if str(

        baseline["baseline"]["baseline_version"]

    ) != "2.0":

        raise ValueError("Expected baseline V2")

    results = []

    for session in SESSIONS:

        result = replay_session(

            session,

            baseline

        )

        display_session(result)

        results.append(result)

    total_frames = sum(

        result["total_frames"]

        for result in results

    )

    total_updates = sum(

        result["statistical_updates"]

        for result in results

    )

    total_v2_alerts = sum(

        result["v2_statistical_alert_updates"]

        for result in results

    )

    total_v3_alerts = sum(

        result["v3_statistical_alert_updates"]

        for result in results

    )

    total_v2_immediate = sum(

        result["v2_immediate_alert_episodes"]

        for result in results

    )

    total_v3_immediate = sum(

        result["v3_immediate_alert_episodes"]

        for result in results

    )

    total_checks = sum(

        len(result["checks"])

        for result in results

    )

    passed_checks = sum(

        sum(result["checks"].values())

        for result in results

    )

    final_hashes = capture_hashes()

    protected_files_unchanged = (

        original_hashes == final_hashes

    )

    all_passed = (

        passed_checks == total_checks

        and protected_files_unchanged

    )

    RESULTS.mkdir(

        parents=True,

        exist_ok=True

    )

    timestamp = datetime.now().strftime(

        "%Y%m%d_%H%M%S_%f"

    )

    report_file = RESULTS / (

        f"recovery_aware_offline_replay_"

        f"{timestamp}.json"

    )

    csv_file = RESULTS / (

        f"recovery_aware_offline_replay_"

        f"{timestamp}.csv"

    )

    report = {

        "participant_id": PARTICIPANT_ID,

        "baseline_version": "2.0",

        "decision_engine_versions": [

            "2.0", "3.0"

        ],

        "analysis_type":

            "RECORDED_MEASUREMENT_DECISION_REPLAY",

        "session_count": len(results),

        "total_frames": total_frames,

        "total_statistical_updates": total_updates,

        "v2_statistical_alert_updates":
            total_v2_alerts,

        "v3_statistical_alert_updates":
            total_v3_alerts,

        "v2_immediate_alert_episodes":
            total_v2_immediate,

        "v3_immediate_alert_episodes":
            total_v3_immediate,

        "checks_passed": passed_checks,

        "total_checks": total_checks,

        "protected_files_unchanged":
            protected_files_unchanged,

        "all_checks_passed": all_passed,

        "session_results": results,

        "runtime_integrated": False,

        "baseline_modified": False,

        "clinical_validation": False,

        "driving_validation": False,

        "limitations": [

            "Replay uses previously recorded measurements.",

            "Historical comparisons are reused.",

            "Webcam and landmark detection are not rerun.",

            "Audio is not physically generated during replay.",

            "Recent evidence thresholds are provisional.",

            "Recordings are from one participant.",

            "Synthetic closures do not establish "
            "actual drowsiness detection accuracy."

        ]

    }

    with report_file.open(

        "w",

        encoding="utf-8"

    ) as file:

        json.dump(

            report,

            file,

            indent=4,

            allow_nan=False

        )

    save_csv(csv_file, results)

    print("\n" + "=" * 75)

    print("FINAL OFFLINE REPLAY VERIFICATION")

    print("=" * 75)

    print(

        f"Sessions replayed: {len(results)}"

    )

    print(f"Total frames: {total_frames}")

    print(

        f"Statistical updates: {total_updates}"

    )

    print(

        f"Verification checks: "
        f"{passed_checks}/{total_checks}"

    )

    print(

        f"V2 statistical ALERT updates: "
        f"{total_v2_alerts}"

    )

    print(

        f"V3 statistical ALERT updates: "
        f"{total_v3_alerts}"

    )

    print(

        f"V2 immediate alert episodes: "
        f"{total_v2_immediate}"

    )

    print(

        f"V3 immediate alert episodes: "
        f"{total_v3_immediate}"

    )

    print(

        f"Protected files unchanged: "
        f"{protected_files_unchanged}"

    )

    print("Runtime integrated: False")

    print("Baseline modified: False")

    print("\nREPORTS SAVED")

    print(report_file)

    print(csv_file)

    if not all_passed:

        raise AssertionError(

            "One or more replay checks failed. "
            "Review the saved report before integration."

        )

    print("\n" + "=" * 75)

    print(

        "RECOVERY-AWARE OFFLINE REPLAY PASSED"

    )

    print("=" * 75)


if __name__ == "__main__":

    main()
#python src/59_recovery_aware_offline_replay.py