
import pandas as pd
import numpy as np

from pathlib import Path
from datetime import datetime


# ==========================================
# 1. CONFIGURATION
# ==========================================

SHORT_CLOSURE_THRESHOLD = 0.5
LONG_CLOSURE_THRESHOLD = 1.0

project_path = Path(__file__).resolve().parent.parent

logs_path = project_path / "logs"
results_path = project_path / "results"

results_path.mkdir(parents=True, exist_ok=True)


# ==========================================
# 2. FIND RECORDED BLINK EVENTS
# ==========================================

event_files = list(
    logs_path.glob("blink_events_*.csv")
)

if not event_files:
    raise FileNotFoundError(
        "No blink event CSV files found."
    )

latest_file = max(
    event_files,
    key=lambda p: p.stat().st_mtime
)

print("\nLoading blink event data...")
print("File:", latest_file.name)

df = pd.read_csv(latest_file)

print("Recorded events:", len(df))


# ==========================================
# 3. VALIDATE EVENT DATA
# ==========================================

required_columns = [

    "event_id",
    "blink_duration",
    "closing_time",
    "closed_eye_time",
    "reopening_time"

]

for column in required_columns:

    if column not in df.columns:

        raise ValueError(
            f"Missing required column: {column}"
        )

if df.empty:

    raise ValueError(
        "The blink event file contains no events."
    )

duration_columns = [

    "blink_duration",
    "closing_time",
    "closed_eye_time",
    "reopening_time"

]

for column in duration_columns:

    df[column] = pd.to_numeric(
        df[column],
        errors="coerce"
    )

valid_mask = (

    np.isfinite(
        df[duration_columns]
    ).all(axis=1)

    &

    (df[duration_columns] >= 0).all(axis=1)

    &

    (df["blink_duration"] > 0)

    &

    np.isclose(

        df["blink_duration"],

        df["closing_time"]
        + df["closed_eye_time"]
        + df["reopening_time"],

        atol=0.00001,
        rtol=0

    )

)

invalid_count = int(
    (~valid_mask).sum()
)

df = df.loc[valid_mask].copy()

print("Valid events:", len(df))
print("Invalid events:", invalid_count)

if df.empty:

    raise ValueError(
        "No valid events available."
    )


# ==========================================
# 4. CLASSIFY EYE CLOSURE EVENTS
# ==========================================

def classify_closure(closed_time):

    if closed_time >= LONG_CLOSURE_THRESHOLD:

        return "PROLONGED_CLOSURE"

    elif closed_time >= SHORT_CLOSURE_THRESHOLD:

        return "EXTENDED_CLOSURE"

    else:

        return "BLINK_CANDIDATE"


df["event_type"] = df[
    "closed_eye_time"
].apply(classify_closure)


# ==========================================
# 5. COUNT EVENT TYPES
# ==========================================

blink_count = int(

    (df["event_type"] == "BLINK_CANDIDATE").sum()

)

extended_count = int(

    (df["event_type"] == "EXTENDED_CLOSURE").sum()

)

long_closure_count = int(

    (df["event_type"] == "PROLONGED_CLOSURE").sum()

)

total_events = len(df)


# ==========================================
# 6. DISPLAY CLASSIFIED EVENTS
# ==========================================

print("\n--- Classified Eye Events ---")

print(

    df[

        [
            "event_id",
            "blink_duration",
            "closed_eye_time",
            "event_type"
        ]

    ].to_string(index=False)

)


# ==========================================
# 7. DISPLAY CLASSIFICATION SUMMARY
# ==========================================

print("\n--- Closure Classification Summary ---")

print("Total valid events:", total_events)

print("Blink candidates:", blink_count)

print("Extended closures:", extended_count)

print("Prolonged closures:", long_closure_count)

print(

    f"Prolonged closure percentage: "
    f"{100 * long_closure_count / total_events:.2f}%"

)

print(

    f"Longest closed-eye time: "
    f"{df['closed_eye_time'].max():.4f}s"

)

print(

    f"Total recorded closed-eye time: "
    f"{df['closed_eye_time'].sum():.4f}s"

)


# ==========================================
# 8. NORMAL BLINK CANDIDATE STATISTICS
# ==========================================

blink_df = df[

    df["event_type"] == "BLINK_CANDIDATE"

]

print("\n--- Blink Candidate Measurements ---")

if not blink_df.empty:

    for column in duration_columns:

        average = blink_df[column].mean()

        print(f"{column}: {average:.4f}s")

else:

    print("No blink candidates detected.")


# ==========================================
# 9. SAVE CLASSIFIED EVENTS
# ==========================================

session_id = datetime.now().strftime(
    "%Y%m%d_%H%M%S_%f"
)

output_path = (

    results_path
    / f"classified_eye_events_{session_id}.csv"

)

df.to_csv(
    output_path,
    index=False
)


# ==========================================
# 10. SAVE SUMMARY
# ==========================================

summary = {

    "source_file": latest_file.name,

    "total_valid_events": total_events,

    "invalid_events": invalid_count,

    "blink_candidates": blink_count,

    "extended_closures": extended_count,

    "long_closure_count": long_closure_count,

    "short_closure_threshold":
        SHORT_CLOSURE_THRESHOLD,

    "long_closure_threshold":
        LONG_CLOSURE_THRESHOLD,

    "total_recorded_closed_eye_time":
        df["closed_eye_time"].sum(),

    "longest_closed_eye_time":
        df["closed_eye_time"].max()

}

summary_path = (

    results_path
    / f"closure_summary_{session_id}.csv"

)

pd.DataFrame(
    [summary]
).to_csv(
    summary_path,
    index=False
)

print("\nClassified events saved to:")
print(output_path)

print("\nSummary saved to:")
print(summary_path)

print("\nClosure classification completed!")

#Get-Item src/15_closure_classification.py | Select-Object Name, Length
#python -u src/15_closure_classification.py