
import argparse
import json
import importlib

from pathlib import Path
from datetime import datetime


ROOT = Path(__file__).resolve().parent.parent

RESULTS = ROOT / "results" / "Generalized_Runtime"

manager = importlib.import_module(
    "89_generalized_baseline_manager"
)

verification = importlib.import_module(
    "96_generalized_baseline_verification"
)

common = importlib.import_module(
    "91_common_personalized_monitoring"
)

bounded = importlib.import_module(
    "87_bounded_closure_runtime"
)

participant_manager = importlib.import_module(
    "participant_manager"
)

runtime = common.runtime

require = verification.require
read_json = verification.read_json
digest = verification.digest
resolve_path = verification.resolve_path

FEATURES = verification.FEATURES


# ==================================================
# 1. LOAD INDEPENDENTLY VERIFIED BASELINE
# ==================================================

def load_verified_candidate(
    participant_id,
    verification_path,
    protected
):

    report = read_json(verification_path)

    require(
        report["participant_id"] == participant_id,
        "Verification participant mismatch."
    )

    require(
        report["status"]
        == "INDEPENDENT_VERIFICATION_PASSED",
        "Independent verification missing."
    )

    require(
        report["baseline_version"] == "3.0"
        and report["independent_loading_verified"] is True
        and report["deviation_engine_compatible"] is True
        and report["protected_files_unchanged"] is True,
        "Independent verification incomplete."
    )

    require(
        report["baseline_activated"] is False
        and report["profile_modified"] is False
        and report["live_runtime_verified"] is False,
        "Unexpected candidate verification state."
    )

    generation_path = resolve_path(
        report["generation_report"]
    )

    require(
        generation_path.is_file()
        and digest(generation_path)
        == report["generation_report_sha256"],
        "Generation report integrity failure."
    )

    protected[generation_path] = digest(
        generation_path
    )

    original = manager.load_baseline(
        participant_id,
        selection="active"
    )

    baseline, baseline_path, participant_dir = (
        verification.verify_provenance(
            participant_id,
            generation_path,
            original,
            protected
        )
    )

    require(
        baseline_path
        == resolve_path(report["baseline_file"]),
        "Verified baseline path mismatch."
    )

    require(
        digest(baseline_path)
        == report["baseline_sha256"],
        "Verified baseline hash mismatch."
    )

    require(
        report["original_baseline_sha256"]
        == original["baseline_sha256"],
        "Original baseline integrity mismatch."
    )

    require(
        baseline["configuration"]
        == report["configuration"],
        "Verified configuration mismatch."
    )

    require(
        baseline["session_ids"]
        == report["session_ids"],
        "Verified session inventory mismatch."
    )

    session_count = len(
        baseline["session_ids"]
    )

    expected_checks = {
        "feature_checks_passed":
            session_count * len(FEATURES),

        "observation_checks_passed":
            session_count * 7,

        "event_checks_passed":
            session_count * 7,

        "statistical_checks_passed":
            len(FEATURES) * 5,

        "aggregate_checks_passed": 8
    }

    for name, expected in expected_checks.items():

        require(
            report[name] == expected,
            f"Incomplete verification: {name}"
        )

        print(
            f"[PASS] {name}: "
            f"{report[name]}/{expected}"
        )

    # Reproduce independent verification before
    # constructing the runtime interface.

    sessions, checks = (
        verification.verify_independent_replay(
            baseline,
            participant_dir
        )
    )

    require(
        all(
            checks[name] == report[name]
            for name in checks
        ),
        "Independent replay check mismatch."
    )

    stats_checks = verification.verify_statistics(
        baseline,
        original,
        sessions
    )

    require(
        stats_checks
        == report["statistical_checks_passed"],
        "Independent statistical verification mismatch."
    )

    aggregates = verification.verify_aggregates(
        baseline,
        sessions
    )

    require(
        set(aggregates)
        == set(report["aggregates"])
        and all(
            verification.close(
                value,
                report["aggregates"][name]
            )
            for name, value in aggregates.items()
        ),
        "Independent aggregate verification mismatch."
    )

    verification.verify_deviation_engine(
        baseline,
        baseline_path,
        original
    )

    profile_path = (
        participant_dir / "profile.json"
    )

    require(
        read_json(profile_path)
        == original["profile"],
        "Participant profile mismatch."
    )

    # Build the common runtime data interface.

    data = dict(original)

    data.update({

        "participant_id": participant_id,

        "baseline": baseline,

        "statistics":
            baseline["baseline_statistics"],

        "configuration":
            baseline["configuration"],

        "baseline_path":
            str(baseline_path),

        "baseline_sha256":
            digest(baseline_path),

        "baseline_version": "3.0",

        "baseline_activated": False,

        "zero_variance_features":
            baseline["zero_variance_features"],

        "reference_duration_seconds":
            baseline["session_duration_seconds"],

        "participant_profile_path":
            str(profile_path),

        "baseline_selection_route":
            "GENERALIZED_EXPERIMENTAL_V3",

        "preference_route":
            "GENERALIZED_EXPERIMENTAL_PREFLIGHT",

        "experimental_selection": True,

        "independent_verification_report":
            str(verification_path),

        "independent_verification_sha256":
            digest(verification_path)
    })

    manager.validate_runtime_data(
        data,
        participant_id
    )

    protected[baseline_path] = digest(
        baseline_path
    )

    protected[profile_path] = digest(
        profile_path
    )

    protected[verification_path] = digest(
        verification_path
    )

    for path, expected in (
        original.get("protected_files", {}).items()
    ):

        protected[Path(path)] = expected

    manager.verify_protected(protected)

    print("\n--- CANDIDATE LOADING SUMMARY ---")
    print("Participant:", participant_id)
    print("Baseline version: 3.0")
    print("Original baseline preserved: YES")
    print("Independent verification: PASS")
    print("Candidate runtime interface: PASS")
    print("Candidate activated: NO")

    return data


# ==================================================
# 2. VERIFY CHECK RESULTS
# ==================================================

def normalize_checks(checks):

    if isinstance(checks, dict):

        values = list(checks.values())

    elif isinstance(checks, list):

        values = [
            item["passed"]
            if isinstance(item, dict)
            else item
            for item in checks
        ]

    else:

        raise RuntimeError(
            "Unsupported verification result."
        )

    require(
        bool(values)
        and all(value is True for value in values),
        "Runtime verification failed."
    )

    return {
        "passed": len(values),
        "total": len(values)
    }


# ==================================================
# 3. COMMON RUNTIME PREFLIGHT
# ==================================================

def run_preflight(data):

    participant_id = data["participant_id"]

    references = (
        common.capture_runtime_references()
    )

    try:

        with common.common_runtime(data):

            require(
                runtime.v3.ACTIVE_BASELINE is data,
                "Candidate baseline connection failed."
            )

            require(
                runtime.final.BASELINE_VERSION == "3.0",
                "Runtime baseline version mismatch."
            )

            runtime_checks = (
                runtime.final.verify_live_runtime(
                    data
                )
            )

            adapter_checks = (
                runtime.v3.run_preflight(
                    data
                )
            )

            runtime_summary = normalize_checks(
                runtime_checks
            )

            adapter_summary = normalize_checks(
                adapter_checks
            )

            with bounded.bounded_runtime(data):

                bounded_checks = (
                    bounded.verify_bounded_runtime(
                        data
                    )
                )

                bounded_summary = normalize_checks(
                    bounded_checks
                )

                print(
                    "\n--- GENERALIZED RUNTIME CONFIGURATION ---"
                )

                print(
                    "Participant:",
                    participant_id
                )

                print("Baseline version: 3.0")

                print(
                    "Open threshold:",
                    data["configuration"][
                        "open_threshold"
                    ]
                )

                print(
                    "Closed threshold:",
                    data["configuration"][
                        "closed_threshold"
                    ]
                )

                print(
                    "Observation window:",
                    data["reference_duration_seconds"]
                )

                print(
                    "Decision engine: Recovery-aware V3"
                )

                print(
                    "Closure monitor: Bounded"
                )

                print(
                    "Audio module: Existing verified module"
                )

    finally:

        require(
            all(
                getattr(module, name) is value
                for module, name, value in references
            ),
            "Original runtime restoration failed."
        )

        print(
            "Original runtime restored: YES"
        )

    return {
        "runtime_checks": runtime_checks,
        "adapter_checks": adapter_checks,
        "bounded_checks": bounded_checks,

        "runtime_summary": runtime_summary,
        "adapter_summary": adapter_summary,
        "bounded_summary": bounded_summary,

        "total_checks_passed": (
            runtime_summary["passed"]
            + adapter_summary["passed"]
            + bounded_summary["passed"]
        ),

        "original_runtime_restored": True
    }


# ==================================================
# 4. MAIN PROGRAM
# ==================================================

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--participant",
        required=True
    )

    parser.add_argument(
        "--verification-report",
        required=True
    )

    args = parser.parse_args()

    participant_id = (
        participant_manager.validate_participant_id(
            args.participant
        )
    )

    verification_path = resolve_path(
        args.verification_report
    )

    require(
        verification_path.is_file(),
        "Verification report not found."
    )

    expected_directory = (
        ROOT / "results"
        / "Generalized_Verification"
        / participant_id
    ).resolve()

    require(
        verification_path.parent
        == expected_directory,
        "Unexpected verification report directory."
    )

    print("=" * 70)
    print("GENERALIZED EXPERIMENTAL RUNTIME INTEGRATION")
    print("=" * 70)

    protected = manager.protected_snapshot()

    protected[verification_path] = digest(
        verification_path
    )

    try:

        data = load_verified_candidate(
            participant_id,
            verification_path,
            protected
        )

        preflight = run_preflight(data)

        require(
            read_json(
                data["participant_profile_path"]
            ) == data["profile"],
            "Participant profile changed."
        )

    finally:

        manager.verify_protected(protected)

    report = {

        "participant_id": participant_id,

        "status":
            "GENERALIZED_RUNTIME_PREFLIGHT_PASSED",

        "verified_at":
            datetime.now().isoformat(),

        "baseline_version":
            data["baseline_version"],

        "baseline_file":
            data["baseline_path"],

        "baseline_sha256":
            data["baseline_sha256"],

        "configuration":
            data["configuration"],

        "verification_report":
            str(verification_path),

        "verification_report_sha256":
            digest(verification_path),

        **preflight,

        "preflight_passed": True,

        "protected_files_verified":
            len(protected),

        "protected_files_unchanged": True,

        "original_baseline_preserved": True,

        "profile_modified": False,

        "baseline_activated": False,

        "webcam_opened": False,

        "physical_audio_played": False,

        "live_runtime_verified": False,

        "clinical_validation": False,

        "driving_validation": False,

        "detection_accuracy_established": False
    }

    output_dir = RESULTS / participant_id

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    stamp = datetime.now().strftime(
        "%Y%m%d_%H%M%S_%f"
    )

    output_path = (
        output_dir
        / f"runtime_preflight_{stamp}.json"
    )

    with output_path.open(
        "x",
        encoding="utf-8"
    ) as file:

        json.dump(
            report,
            file,
            indent=2,
            allow_nan=False
        )

    manager.verify_protected(protected)

    print("\n" + "=" * 70)
    print("FINAL GENERALIZED RUNTIME SUMMARY")
    print("=" * 70)

    print("Participant:", participant_id)
    print("Baseline version: 3.0")

    for label, key in [

        ("Runtime checks", "runtime_summary"),

        ("Adapter checks", "adapter_summary"),

        ("Bounded closure checks", "bounded_summary")
    ]:

        item = preflight[key]

        print(
            f"{label}: "
            f"{item['passed']}/{item['total']}"
        )

    print(
        "Total runtime checks passed:",
        preflight["total_checks_passed"]
    )

    print(
        "Protected files verified:",
        len(protected)
    )

    print("Protected files unchanged: YES")
    print("Original runtime restored: YES")
    print("Existing baselines preserved: YES")
    print("Participant profile modified: NO")
    print("New baseline activated: NO")
    print("Webcam opened: NO")
    print("Physical audio played: NO")

    print("\nIntegration report:", output_path)

    print(
        "\nGENERALIZED RUNTIME PREFLIGHT PASSED"
    )


if __name__ == "__main__":
    main()
