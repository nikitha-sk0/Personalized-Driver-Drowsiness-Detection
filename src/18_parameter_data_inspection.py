
import pandas as pd
import json

from pathlib import Path


# ==========================================
# 1. PROJECT PATHS
# ==========================================

project_path = Path(__file__).resolve().parent.parent

logs_path = project_path / "logs"
results_path = project_path / "results"


# ==========================================
# 2. FIND RECORDED CSV FILES
# ==========================================

csv_files = sorted(
    list(logs_path.glob("*.csv"))
    + list(results_path.glob("*.csv")),
    key=lambda p: p.stat().st_mtime,
    reverse=True
)

print("\n--- Available Measurement Files ---")

if not csv_files:
    raise FileNotFoundError(
        "No recorded CSV files found."
    )

inspection_results = []


# ==========================================
# 3. INSPECT EACH FILE
# ==========================================

for index, file_path in enumerate(csv_files, 1):

    print("\n" + "=" * 60)

    print("File number:", index)
    print("File name:", file_path.name)
    print("Folder:", file_path.parent.name)

    try:

        data = pd.read_csv(file_path)

        print("Total rows:", len(data))
        print("Total columns:", len(data.columns))

        print("\nColumn names:")

        for column in data.columns:
            print("-", column)

        print("\nFirst two rows:")

        print(data.head(2).to_string(index=False))

        print("\nMissing values:")

        missing = data.isna().sum()
        missing = missing[missing > 0]

        if missing.empty:
            print("No missing values.")
        else:
            print(missing.to_string())

        inspection_results.append({

            "file_name": file_path.name,

            "folder": file_path.parent.name,

            "rows": len(data),

            "columns": data.columns.tolist(),

            "missing_values": {
                str(key): int(value)
                for key, value in missing.items()
            }

        })

    except Exception as error:

        print("Inspection error:", error)

        inspection_results.append({
            "file_name": file_path.name,
            "error": str(error)
        })


# ==========================================
# 4. SAVE INSPECTION REPORT
# ==========================================

results_path.mkdir(
    parents=True,
    exist_ok=True
)

output_path = (
    results_path / "parameter_data_inspection.json"
)

with open(
    output_path,
    "w",
    encoding="utf-8"
) as file:

    json.dump(
        inspection_results,
        file,
        indent=4
    )


# ==========================================
# 5. FINAL SUMMARY
# ==========================================

print("\n--- Data Inspection Summary ---")

print("Files inspected:", len(csv_files))

print("Files read successfully:", sum(
    "error" not in item
    for item in inspection_results
))

print("Inspection report saved to:")
print(output_path)

print("\nStage 15 data inspection completed.")
#python -u src/18_parameter_data_inspection.py