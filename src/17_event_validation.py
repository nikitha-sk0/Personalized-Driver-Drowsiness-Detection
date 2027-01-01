
import pandas as pd
import numpy as np
import json

from pathlib import Path
from datetime import datetime


# ==========================================
# 1. PROJECT CONFIGURATION
# ==========================================

project_path = Path(__file__).resolve().parent.parent

logs_path = project_path / "logs"
results_path = project_path / "results"

results_path.mkdir(parents=True, exist_ok=True)

TOLERANCE = 0.00001

SHORT_THRESHOLD = 0.5
LONG_THRESHOLD = 1.0


# ==========================================
# 2. LOAD RECORDED DATA
# ==========================================

event_files = list(
    logs_path.glob("blink_events_*.csv")
)

classified_files = list(
    results_path.glob("classified_eye_events_*.csv")
)

if not event_files or not classified_files:
    raise FileNotFoundError(
        "Required event CSV files are missing."
    )

event_file = max(
    event_files,
    key=lambda p: p.stat().st_mtime
)

classified_file = max(
    classified_files,
    key=lambda p: p.stat().st_mtime
)

events = pd.read_csv(event_file)
classified = pd.read_csv(classified_file)

print("\n--- Event Data Loaded ---")

print("Raw event file:", event_file.name)
print("Classified file:", classified_file.name)
print("Recorded events:", len(events))
print("Classified events:", len(classified))

if events.empty or classified.empty:
    raise ValueError("Event data is empty.")


# ==========================================
# 3. VALIDATION FUNCTION
# ==========================================

checks = {}


def validate(name, condition):

    passed = bool(condition)

    checks[name] = passed

    status = "PASSED" if passed else "FAILED"

    print(f"{name}: {status}")


print("\n--- Event Validation Tests ---")


# ==========================================
# 4. REQUIRED COLUMN VALIDATION
# ==========================================

timestamp_columns = [
    "start_time",
    "closed_start",
    "reopening_start",
    "end_time"
]

duration_columns = [
    "blink_duration",
    "closing_time",
    "closed_eye_time",
    "reopening_time"
]

required_columns = (
    ["event_id"]
    + timestamp_columns
    + duration_columns
)

validate(
    "Required columns available",
    all(c in events.columns for c in required_columns)
    and all(
        c in classified.columns
        for c in required_columns + ["event_type"]
    )
)

if not checks["Required columns available"]:
    raise ValueError("Required columns are missing.")

numeric_columns = timestamp_columns + duration_columns

for column in numeric_columns:

    events[column] = pd.to_numeric(
        events[column],
        errors="coerce"
    )

    classified[column] = pd.to_numeric(
        classified[column],
        errors="coerce"
    )


# ==========================================
# 5. NUMERIC DATA VALIDATION
# ==========================================

validate(
    "All measurements are finite",
    np.isfinite(events[numeric_columns]).all().all()
    and np.isfinite(
        classified[numeric_columns]
    ).all().all()
)

validate(
    "All durations are non-negative",
    (events[duration_columns] >= 0).all().all()
)

validate(
    "Positive total event durations",
    (events["blink_duration"] > 0).all()
)


# ==========================================
# 6. EVENT ID VALIDATION
# ==========================================

validate(
    "Unique event IDs",
    events["event_id"].is_unique
    and classified["event_id"].is_unique
    and events["event_id"].notna().all()
    and classified["event_id"].notna().all()
)

validate(
    "Event IDs are sequential",
    events["event_id"].tolist()
    == list(range(1, len(events) + 1))
)


# ==========================================
# 7. TIMESTAMP VALIDATION
# ==========================================

timestamp_order = (

    (events["start_time"] >= 0)

    &

    (events["start_time"]
     <= events["closed_start"])

    &

    (events["closed_start"]
     <= events["reopening_start"])

    &

    (events["reopening_start"]
     <= events["end_time"])

    &

    (events["end_time"]
     > events["start_time"])

)

validate(
    "Correct timestamp sequence",
    timestamp_order.all()
)

ordered_events = events.sort_values(
    "start_time"
)

starts = ordered_events["start_time"].to_numpy()
ends = ordered_events["end_time"].to_numpy()

validate(
    "No overlapping events",
    np.all(starts[1:] >= ends[:-1] - TOLERANCE)
)


# ==========================================
# 8. DURATION VALIDATION
# ==========================================

validate(
    "Closing time calculation",
    np.allclose(
        events["closing_time"],
        events["closed_start"] - events["start_time"],
        atol=TOLERANCE,
        rtol=0
    )
)

validate(
    "Closed-eye time calculation",
    np.allclose(
        events["closed_eye_time"],
        events["reopening_start"] - events["closed_start"],
        atol=TOLERANCE,
        rtol=0
    )
)

validate(
    "Reopening time calculation",
    np.allclose(
        events["reopening_time"],
        events["end_time"] - events["reopening_start"],
        atol=TOLERANCE,
        rtol=0
    )
)

validate(
    "Total duration calculation",
    np.allclose(
        events["blink_duration"],
        events["end_time"] - events["start_time"],
        atol=TOLERANCE,
        rtol=0
    )
)

validate(
    "Duration components match total duration",
    np.allclose(
        events["blink_duration"],
        events["closing_time"]
        + events["closed_eye_time"]
        + events["reopening_time"],
        atol=TOLERANCE,
        rtol=0
    )
)


# ==========================================
# 9. CLASSIFICATION VALIDATION
# ==========================================

def expected_classification(closed_time):

    if closed_time >= LONG_THRESHOLD:
        return "PROLONGED_CLOSURE"

    elif closed_time >= SHORT_THRESHOLD:
        return "EXTENDED_CLOSURE"

    return "BLINK_CANDIDATE"


expected_labels = classified[
    "closed_eye_time"
].apply(expected_classification)

validate(
    "Correct closure classification",
    (classified["event_type"] == expected_labels).all()
)

validate(
    "Raw and classified event IDs match",
    len(events) == len(classified)
    and set(events["event_id"])
    == set(classified["event_id"])
)

raw_sorted = events.sort_values("event_id")
classified_sorted = classified.sort_values("event_id")

same_measurements = False

if len(raw_sorted) == len(classified_sorted):

    same_measurements = np.allclose(
        raw_sorted[numeric_columns].to_numpy(),
        classified_sorted[numeric_columns].to_numpy(),
        atol=TOLERANCE,
        rtol=0
    )

validate(
    "Raw and classified measurements match",
    same_measurements
)


# ==========================================
# 10. MEASUREMENT QUALITY TEST VERIFICATION
# ==========================================

quality_file = (
    results_path / "measurement_quality_tests.json"
)

quality_ok = False

if quality_file.exists():

    with open(
        quality_file,
        "r",
        encoding="utf-8"
    ) as file:

        quality = json.load(file)

    quality_ok = (

        quality["all_valid"]["time_coverage_percent"]
        == 100.0

        and

        quality["missing_measurement"][
            "time_coverage_percent"
        ] == 50.0

        and

        quality["large_gap"]["large_gaps"] == 1

        and

        quality["all_invalid"]["measurement_quality"]
        == "INSUFFICIENT_DATA"

    )

validate(
    "Saved measurement quality test results",
    quality_ok
)


# ==========================================
# 11. FINAL VALIDATION SUMMARY
# ==========================================

passed_tests = sum(checks.values())
total_tests = len(checks)

failed_tests = total_tests - passed_tests

print("\n--- Final Validation Summary ---")

print("Total tests:", total_tests)
print("Passed tests:", passed_tests)
print("Failed tests:", failed_tests)

print(
    f"Test pass percentage: "
    f"{100 * passed_tests / total_tests:.2f}%"
)

print("\n--- Recorded Event Summary ---")

print("Total events:", len(events))

print(
    "Blink candidates:",
    int(
        (classified["event_type"]
         == "BLINK_CANDIDATE").sum()
    )
)

print(
    "Extended closures:",
    int(
        (classified["event_type"]
         == "EXTENDED_CLOSURE").sum()
    )
)

print(
    "Prolonged closures:",
    int(
        (classified["event_type"]
         == "PROLONGED_CLOSURE").sum()
    )
)


# ==========================================
# 12. SAVE VALIDATION REPORT
# ==========================================

report = {

    "validation_date":
        datetime.now().isoformat(),

    "raw_event_file":
        event_file.name,

    "classified_event_file":
        classified_file.name,

    "total_events":
        len(events),

    "total_tests":
        total_tests,

    "passed_tests":
        passed_tests,

    "failed_tests":
        failed_tests,

    "validation_status":
        "PASSED" if failed_tests == 0 else "FAILED",

    "individual_checks":
        checks

}

output_path = (
    results_path / "event_validation_report.json"
)

with open(
    output_path,
    "w",
    encoding="utf-8"
) as file:

    json.dump(
        report,
        file,
        indent=4
    )

print("\nValidation report saved to:")
print(output_path)

if failed_tests == 0:

    print("\nAll event consistency checks passed!")
    print("Stage 14 implementation checks completed!")

else:

    print("\nValidation failed.")
    print("Review failed checks before proceeding.")
#Get-Item src/17_event_validation.py | Select-Object Name, Length
#python -u src/17_event_validation.py