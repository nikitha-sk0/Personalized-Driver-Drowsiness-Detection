
import json
import math
from pathlib import Path
from datetime import datetime
import shutil

# ==========================================
# 1. PROJECT PATHS
# ==========================================

ROOT = Path(__file__).resolve().parent.parent

PARTICIPANT_ID = "P001"

profile_path = (
    ROOT / "baseline" / "profiles"
    / PARTICIPANT_ID / "profile.json"
)

calibration_path = (
    ROOT / "baseline"
    / "ear_calibration_20261209_155225_580646.json"
)

# ==========================================
# 2. LOAD FILES
# ==========================================

if not profile_path.exists():
    raise FileNotFoundError("Participant profile not found.")

if not calibration_path.exists():
    raise FileNotFoundError("Calibration file not found.")

with open(profile_path, "r", encoding="utf-8") as file:
    profile = json.load(file)

with open(calibration_path, "r", encoding="utf-8") as file:
    calibration = json.load(file)

# ==========================================
# 3. VERIFY PARTICIPANT
# ==========================================

if profile.get("consent_confirmed") is not True:
    raise ValueError("Participant consent is required.")

if profile.get("completed_sessions", 0) != 0:
    raise ValueError("Baseline sessions already exist.")

if profile.get("calibration_file") is not None:
    raise ValueError("A calibration is already linked.")

# ==========================================
# 4. EXTRACT CALIBRATION VALUES
# ==========================================

open_median = float(calibration["open_ear_median"])
closed_median = float(calibration["closed_ear_median"])

open_threshold = float(calibration["open_threshold"])
closed_threshold = float(calibration["closed_threshold"])

open_coverage = calibration["open_measurement_coverage"]
closed_coverage = calibration["closed_measurement_coverage"]

# ==========================================
# 5. VERIFY CALIBRATION
# ==========================================

values = [
    closed_median,
    closed_threshold,
    open_threshold,
    open_median
]

if not all(math.isfinite(v) for v in values):
    raise ValueError("Invalid EAR values.")

if not (
    0 <= closed_median
    < closed_threshold
    < open_threshold
    < open_median
):
    raise ValueError("Invalid EAR threshold ordering.")

if not (
    0.90 <= open_coverage <= 1.0
    and 0.90 <= closed_coverage <= 1.0
):
    raise ValueError("Insufficient calibration coverage.")

if calibration["open_sample_count"] <= 0:
    raise ValueError("No open-eye samples.")

if calibration["closed_sample_count"] <= 0:
    raise ValueError("No closed-eye samples.")

# ==========================================
# 6. BACKUP EXISTING PROFILE
# ==========================================

timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")

backup_path = profile_path.with_name(
    f"profile_backup_{timestamp}.json"
)

shutil.copy2(profile_path, backup_path)

# ==========================================
# 7. LINK CALIBRATION
# ==========================================

profile["calibration_file"] = (
    calibration_path.relative_to(ROOT).as_posix()
)

profile["calibration_status"] = "PROVISIONAL"

profile["calibration_session_id"] = (
    calibration["session_id"]
)

profile["calibration_thresholds"] = {
    "open_ear_median": open_median,
    "closed_ear_median": closed_median,
    "open_threshold": open_threshold,
    "closed_threshold": closed_threshold
}

profile["calibration_linked_at"] = (
    datetime.now().isoformat()
)

# ==========================================
# 8. SAVE UPDATED PROFILE
# ==========================================

temp_path = profile_path.with_suffix(".tmp")

with open(temp_path, "w", encoding="utf-8") as file:
    json.dump(profile, file, indent=4)

temp_path.replace(profile_path)

# ==========================================
# 9. DISPLAY SUMMARY
# ==========================================

print("\n--- Participant Calibration Summary ---")

print("Participant:", PARTICIPANT_ID)
print("Open-eye median EAR:", round(open_median, 4))
print("Closed-eye median EAR:", round(closed_median, 4))
print("Open threshold:", round(open_threshold, 4))
print("Closed threshold:", round(closed_threshold, 4))

print(f"Open coverage: {open_coverage * 100:.2f}%")
print(f"Closed coverage: {closed_coverage * 100:.2f}%")

print("Calibration status:", profile["calibration_status"])
print("Baseline status:", profile["baseline_status"])

print("\nBackup saved to:")
print(backup_path)

print("\nUpdated profile saved to:")
print(profile_path)

print("\nCalibration linked successfully!")
print("Independent threshold validation is still required.")


#python src/25_link_calibration.py