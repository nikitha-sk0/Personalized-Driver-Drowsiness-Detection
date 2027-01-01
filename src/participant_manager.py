
import json
import re
from pathlib import Path


# ==========================================
# 1. PROJECT PATHS
# ==========================================

ROOT = Path(__file__).resolve().parent.parent

PROFILES_DIR = ROOT / "baseline" / "profiles"


# ==========================================
# 2. VALIDATE PARTICIPANT ID
# ==========================================

def validate_participant_id(participant_id):

    participant_id = participant_id.strip().upper()

    if not re.fullmatch(r"P[0-9]{3,}", participant_id):
        raise ValueError(
            "Invalid participant ID. Use a format such as P001."
        )

    return participant_id


# ==========================================
# 3. GET PARTICIPANT PATHS
# ==========================================

def get_participant_paths(participant_id):

    participant_id = validate_participant_id(participant_id)

    participant_dir = PROFILES_DIR / participant_id

    return {
        "participant_dir": participant_dir,
        "profile_path": participant_dir / "profile.json",
        "calibration_dir": participant_dir / "calibration",
        "sessions_dir": participant_dir / "sessions"
    }


# ==========================================
# 4. LIST REGISTERED PARTICIPANTS
# ==========================================

def list_participants():

    if not PROFILES_DIR.is_dir():
        return []

    participants = []

    for folder in PROFILES_DIR.iterdir():

        if (
            folder.is_dir()
            and re.fullmatch(r"P[0-9]{3,}", folder.name)
            and (folder / "profile.json").is_file()
        ):
            participants.append(folder.name)

    return sorted(
        participants,
        key=lambda participant_id: (
            int(participant_id[1:]),
            participant_id
        )
    )


# ==========================================
# 5. LOAD AND VALIDATE PARTICIPANT
# ==========================================

def load_participant(participant_id):

    participant_id = validate_participant_id(participant_id)

    paths = get_participant_paths(participant_id)

    profile_path = paths["profile_path"]

    if not profile_path.is_file():
        raise FileNotFoundError(
            f"Participant {participant_id} is not registered."
        )

    with open(profile_path, "r", encoding="utf-8") as file:
        profile = json.load(file)

    if not isinstance(profile, dict):
        raise ValueError("Invalid participant profile.")

    if profile.get("participant_id") != participant_id:
        raise ValueError("Participant ID mismatch in profile.")

    if profile.get("consent_confirmed") is not True:
        raise ValueError("Participant consent is required.")

    return profile


# ==========================================
# 6. SELECT PARTICIPANT
# ==========================================

def select_participant():

    participants = list_participants()

    if not participants:
        raise ValueError("No registered participants found.")

    print("\n--- Registered Participants ---")

    for participant_id in participants:

        print(participant_id)

    selected_id = input(
        "\nEnter participant ID: "
    )

    selected_id = validate_participant_id(selected_id)

    profile = load_participant(selected_id)

    return selected_id, profile


# ==========================================
# 7. INDEPENDENT MODULE TEST
# ==========================================

def main():

    try:

        participant_id, profile = select_participant()

        paths = get_participant_paths(participant_id)

        print("\n--- Selected Participant ---")

        print("Participant ID:", participant_id)

        print("Consent confirmed:",
              profile["consent_confirmed"])

        print("Calibration status:",
              profile["calibration_status"])

        print("Baseline status:",
              profile["baseline_status"])

        print("Completed sessions:",
              profile["completed_sessions"])

        print("Required sessions:",
              profile["required_sessions"])

        print("\nParticipant directory:")
        print(paths["participant_dir"])

        print("\nProfile location:")
        print(paths["profile_path"])

        print("\nParticipant selection successful!")

    except (ValueError, OSError, KeyError) as error:

        print("\nParticipant selection failed.")
        print("Reason:", error)

        raise SystemExit(1)


if __name__ == "__main__":
    main()

#python .\src\participant_manager.py