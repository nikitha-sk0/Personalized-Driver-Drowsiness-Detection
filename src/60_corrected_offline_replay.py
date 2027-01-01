
import ast
import hashlib
import runpy

from pathlib import Path


# ==========================================================
# 1. PROJECT CONFIGURATION
# ==========================================================

PROJECT = Path(__file__).resolve().parents[1]

SRC = PROJECT / "src"

ORIGINAL_FILE = (
    SRC / "59_recovery_aware_offline_replay.py"
)

CORRECTED_FILE = (
    SRC / "59_recovery_aware_offline_replay_corrected.py"
)


# ==========================================================
# 2. FILE INTEGRITY
# ==========================================================

def calculate_hash(path):

    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest()


# ==========================================================
# 3. TIMESTAMP SYNCHRONIZATION
# ==========================================================

SYNCHRONIZATION_CODE = '''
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

'''


# ==========================================================
# 4. GENERATE CORRECTED REPLAY
# ==========================================================

def generate_corrected_replay():

    if not ORIGINAL_FILE.is_file():

        raise FileNotFoundError(
            f"Original replay missing: {ORIGINAL_FILE}"
        )

    source = ORIGINAL_FILE.read_text(
        encoding="utf-8-sig"
    )

    tree = ast.parse(source)

    replay_functions = [

        node for node in tree.body

        if isinstance(node, ast.FunctionDef)

        and node.name == "replay_session"

    ]

    if len(replay_functions) != 1:

        raise RuntimeError(
            "Expected exactly one replay_session function."
        )

    replay_function = replay_functions[0]

    timestamp_assignments = []

    for node in ast.walk(replay_function):

        if not isinstance(node, ast.Assign):

            continue

        if len(node.targets) != 1:

            continue

        target = node.targets[0]

        if not isinstance(target, ast.Name):

            continue

        if target.id != "timestamp":

            continue

        value = node.value

        if not isinstance(value, ast.Subscript):

            continue

        if not isinstance(value.value, ast.Name):

            continue

        if value.value.id != "frame":

            continue

        if not isinstance(value.slice, ast.Constant):

            continue

        if value.slice.value != "timestamp":

            continue

        timestamp_assignments.append(node)

    if len(timestamp_assignments) != 1:

        raise RuntimeError(
            "Could not uniquely locate the frame timestamp."
        )

    assignment = timestamp_assignments[0]

    if assignment.col_offset != 8:

        raise RuntimeError(
            "Unexpected replay source indentation."
        )

    lines = source.splitlines(keepends=True)

    insertion_index = assignment.end_lineno

    lines.insert(
        insertion_index,
        SYNCHRONIZATION_CODE
    )

    corrected_source = "".join(lines)

    # Confirm that the generated Python code is valid.

    compile(
        corrected_source,
        str(CORRECTED_FILE),
        "exec"
    )

    # Preserve any previously generated different version.

    if CORRECTED_FILE.exists():

        existing = CORRECTED_FILE.read_text(
            encoding="utf-8"
        )

        if existing != corrected_source:

            raise FileExistsError(
                "A different corrected file already exists. "
                "It will not be overwritten."
            )

    else:

        CORRECTED_FILE.write_text(
            corrected_source,
            encoding="utf-8"
        )

    return CORRECTED_FILE


# ==========================================================
# 5. SYNTHETIC PRECISION TESTS
# ==========================================================

def synchronize_timestamp(frame_time, update_time):

    if abs(frame_time - update_time) <= 0.000001:

        return update_time

    return frame_time


def test_timestamp_synchronization():

    tests = [

        (
            "Negative rounding difference",
            335.133804,
            335.1338044000004,
            True
        ),

        (
            "Positive rounding difference",
            330.126406,
            330.12640570000804,
            True
        ),

        (
            "Exact timestamp match",
            340.0,
            340.0,
            True
        ),

        (
            "Unrelated earlier frame preserved",
            339.97,
            340.0,
            False
        ),

        (
            "Unrelated later frame preserved",
            340.03,
            340.0,
            False
        )

    ]

    passed = 0

    for name, frame_time, update_time, should_match in tests:

        synchronized = synchronize_timestamp(
            frame_time,
            update_time
        )

        expected = (
            update_time if should_match else frame_time
        )

        success = synchronized == expected

        print(
            f"[{'PASS' if success else 'FAIL'}] {name}"
        )

        passed += int(success)

    if passed != len(tests):

        raise AssertionError(
            "Timestamp synchronization tests failed."
        )

    print(
        f"\nTimestamp tests: {passed}/{len(tests)}"
    )


# ==========================================================
# 6. MAIN PROGRAM
# ==========================================================

def main():

    print("=" * 75)

    print(
        "STAGE 18.7.4.4 - CORRECTED OFFLINE REPLAY"
    )

    print("=" * 75)

    print("Mode: OFFLINE REPLAY")

    print("Correction: Timestamp synchronization")

    print("Decision engine modified: False")

    print("Baseline modified: False")

    original_hash = calculate_hash(ORIGINAL_FILE)

    print("\nTIMESTAMP SYNCHRONIZATION TESTS")

    print("-" * 65)

    test_timestamp_synchronization()

    corrected_path = generate_corrected_replay()

    print("\nCORRECTED SOURCE VERIFICATION")

    print("-" * 65)

    print("[PASS] Original replay source located")

    print("[PASS] Timestamp synchronization inserted")

    print("[PASS] Corrected Python syntax verified")

    print("[PASS] Original source preserved")

    print("\nCorrected file:")

    print(corrected_path)

    print("\nEXECUTING COMPLETE OFFLINE REPLAY")

    print("=" * 75)

    try:

        runpy.run_path(
            str(corrected_path),
            run_name="__main__"
        )

    finally:

        unchanged = (
            original_hash
            == calculate_hash(ORIGINAL_FILE)
        )

        print("\nOriginal program 59 unchanged:", unchanged)

        if not unchanged:

            raise AssertionError(
                "Original replay source was modified."
            )

    print("\n" + "=" * 75)

    print("CORRECTED OFFLINE REPLAY COMPLETED")

    print("=" * 75)


if __name__ == "__main__":

    main()
#python src/60_corrected_offline_replay.py