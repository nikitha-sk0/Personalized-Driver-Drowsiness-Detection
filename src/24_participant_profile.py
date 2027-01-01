import json
import re
from pathlib import Path
from datetime import datetime


# 1. Project paths

PROJECT_DIR = Path(__file__).resolve().parent.parent

BASELINE_DIR = PROJECT_DIR / "baseline"

PROFILES_DIR = BASELINE_DIR / "profiles"

PROFILES_DIR.mkdir(parents=True, exist_ok=True)


# 2. Participant profile creation

def create_participant():

    print("\n--- Participant Profile Creation ---")

    participant_id = input(
        "Enter participant ID (example P001): "
    ).strip().upper()

    if not re.fullmatch(r"P[0-9]{3,}", participant_id):
        print("Invalid participant ID!")
        print("Use a format such as P001.")
        return

    participant_dir = PROFILES_DIR / participant_id

    profile_path = participant_dir / "profile.json"

    if profile_path.exists():

        print("\nParticipant already exists!")

        with open(
            profile_path, "r", encoding="utf-8"
        ) as f:
            profile = json.load(f)

        print(json.dumps(profile, indent=4))

        return

    consent = input(
        "Has the participant agreed to recording? (y/n): "
    ).strip().lower()

    if consent != "y":
        print("Profile creation cancelled.")
        return


    # 3. Create participant folders

    participant_dir.mkdir(
        parents=True, exist_ok=True
    )

    (participant_dir / "calibration").mkdir(
        exist_ok=True
    )

    (participant_dir / "sessions").mkdir(
        exist_ok=True
    )


    # 4. Create profile

    profile = {
        "participant_id": participant_id,

        "created_at": datetime.now().isoformat(
            timespec="seconds"
        ),

        "consent_confirmed": True,

        "calibration_status": "PENDING",

        "calibration_file": None,

        "baseline_status": "PENDING",

        "required_sessions": 3,

        "completed_sessions": 0,

        "session_duration_seconds": 300,

        "minimum_time_coverage_percent": 90.0,

        "session_ids": [],

        "baseline_file": None,

        "clinical_validation": False
    }


    # 5. Save profile

    with open(
        profile_path, "x", encoding="utf-8"
    ) as f:
        json.dump(profile, f, indent=4)


    # 6. Display summary

    print("\n--- Participant Profile Summary ---")

    print(f"Participant ID: {participant_id}")

    print("Consent confirmed: Yes")

    print("Calibration status: PENDING")

    print("Baseline status: PENDING")

    print("Required sessions: 3")

    print("Duration per session: 300 seconds")

    print("Minimum time coverage: 90%")

    print("\nProfile saved successfully!")

    print(profile_path)

    print("\nParticipant profile creation completed!")


# 7. Main execution

if __name__ == "__main__":
    create_participant()

#python src/24_participant_profile.py