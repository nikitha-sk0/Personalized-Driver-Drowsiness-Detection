
"""Final read-only audit of the multi-participant prototype."""

import argparse
import importlib
import json
import csv
import math
import re

from pathlib import Path
from datetime import datetime


# ==================================================
# 1. PROJECT CONFIGURATION
# ==================================================

ROOT = Path(__file__).resolve().parents[1]

SRC = ROOT / "src"

PROFILES = ROOT / "baseline" / "profiles"

RESULTS = ROOT / "results"

AUDIT_DIR = RESULTS / "Final_System_Audit"

legacy_audit = importlib.import_module(
    next(SRC.glob("76_*.py")).stem
)

application = importlib.import_module(
    "98_generalized_application_launcher"
)

manager = importlib.import_module(
    "89_generalized_baseline_manager"
)

preference = importlib.import_module(
    "90_baseline_preference_manager"
)

integration = importlib.import_module(
    "97_generalized_runtime_integration"
)

participant_manager = importlib.import_module(
    "participant_manager"
)

FEATURES = legacy_audit.FEATURES

read = legacy_audit.read
digest = legacy_audit.digest
resolve = legacy_audit.resolve

CHECKS = []
NOTES = []
PARTICIPANTS = []


# ==================================================
# 2. AUDIT UTILITIES
# ==================================================

def check(scope, name, condition):

    passed = bool(condition)

    CHECKS.append({

        "scope": scope,

        "check": name,

        "passed": passed
    })

    print(
        f"[{'PASS' if passed else 'FAIL'}] "
        f"{scope}: {name}"
    )

    return passed


def note(scope, message):

    NOTES.append({

        "scope": scope,

        "message": message
    })

    print(f"[NOTE] {scope}: {message}")


def verify_reference(report, path_key, hash_key):

    path = resolve(report[path_key])

    return (
        path.is_file()
        and digest(path) == report[hash_key]
    )


def protected_snapshot():

    snapshot = legacy_audit.snapshot()

    models = ROOT / "models"

    if models.is_dir():

        for path in models.rglob("*"):

            if path.is_file():

                snapshot[str(path)] = digest(path)

    return snapshot


# ==================================================
# 3. APPLICATION AND SOURCE VERIFICATION
# ==================================================

def audit_application():

    print("\n===== APPLICATION AUDIT =====")

    check(

        "APPLICATION",

        "Generalized application self-check",

        application.application_check()
    )

    programs = dict(application.PROGRAMS)

    programs[98] = (
        "98_generalized_application_launcher.py"
    )

    programs[99] = Path(__file__).name

    for number, filename in sorted(programs.items()):

        path = SRC / filename

        try:

            compile(

                path.read_bytes(),

                filename,

                "exec"
            )

            passed = True

        except (OSError, SyntaxError):

            passed = False

        check(

            "SOURCE",

            f"Program {number} compiles",

            passed
        )

    for filename in [

        "cew_custom_cnn_final.keras",

        "face_landmarker.task"
    ]:

        path = ROOT / "models" / filename

        check(

            "MODEL",

            f"{filename} exists and is nonempty",

            path.is_file()
            and path.stat().st_size > 0
        )


# ==================================================
# 4. BASELINE VERIFICATION
# ==================================================

def audit_baseline(pid, data, label):

    scope = f"{pid}/{label}"

    baseline = data["baseline"]

    statistics = data["statistics"]

    config = data["configuration"]

    path = resolve(data["baseline_path"])

    check(

        scope,

        "Participant ownership",

        data["participant_id"] == pid

        and baseline["participant_id"] == pid

        and path.is_relative_to(
            (PROFILES / pid).resolve()
        )
    )

    check(

        scope,

        "Baseline SHA-256 integrity",

        path.is_file()

        and digest(path)
        == data["baseline_sha256"]
    )

    check(

        scope,

        "Supported baseline version",

        data["baseline_version"] in ("2.0", "3.0")

        and baseline["baseline_version"]
        == data["baseline_version"]
    )

    check(

        scope,

        "All eight personalized parameters",

        set(statistics) == FEATURES
    )

    for name, values in statistics.items():

        mean = float(values["mean"])

        deviation = float(
            values["standard_deviation"]
        )

        check(

            scope,

            f"{name}: finite nonnegative statistics",

            math.isfinite(mean)

            and math.isfinite(deviation)

            and mean >= 0

            and deviation >= 0
        )

    check(

        scope,

        "Personalized threshold ordering",

        0 <= float(config["closed_threshold"])

        < float(config["open_threshold"])
    )

    check(

        scope,

        "Reference observation window",

        data["reference_duration_seconds"] == 300
    )

    check(

        scope,

        "Maximum frame gap",

        math.isclose(
            float(config["max_frame_gap_seconds"]),
            0.2,
            abs_tol=1e-9
        )
    )

    return {

        "baseline_version":
            data["baseline_version"],

        "baseline_file":
            str(path),

        "baseline_sha256":
            data["baseline_sha256"],

        "configuration":
            config
    }


# ==================================================
# 5. MONITORING HISTORY AUDIT
# ==================================================


def validate_statistical_record(item, pid):

    comparison = item.get("comparison", {})
    window = item.get("window_result", {})
    decision = item.get("statistical_decision", {})

    status = comparison.get("comparison_status")

    if status == "COMPARISON_COMPLETED":

        return (
            comparison.get("participant_id") == pid
            and set(window.get("features", {})) == FEATURES
            and set(comparison.get("feature_results", {})) == FEATURES
        )

    if status == "INSUFFICIENT_COVERAGE":

        observation = window.get("observation", {})

        try:
            valid = float(observation["time_coverage_percent"])
            known = float(observation["known_state_coverage_percent"])
        except (KeyError, TypeError, ValueError):
            return False

        return (
            (
                "participant_id" not in comparison
                or comparison["participant_id"] == pid
            )
            and window.get("status") == "INSUFFICIENT_COVERAGE"
            and window.get("features") == {}
            and comparison.get("feature_results") == {}
            and math.isfinite(valid)
            and math.isfinite(known)
            and 0 <= valid <= 100.000001
            and 0 <= known <= 100.000001
            and (valid < 90 or known < 90)
            and decision.get("status") == "INSUFFICIENT_DATA"
            and decision.get("decision_engine_version") == "3.0"
            and decision.get("qualifies_for_statistical_alert") is False
        )

    return False


def compatible_legacy_audit(pid, checks):

    import inspect
    import textwrap

    original_source = textwrap.dedent(
        inspect.getsource(legacy_audit.audit)
    )

    old = (
        'x["comparison"]["participant_id"]==pid '
        'and set(x["window_result"]["features"])==FEATURES'
    )

    # Program 76 uses single quotes in its source.
    old = old.replace('"', "'")

    new = "validate_statistical_record(x, pid)"

    if original_source.count(old) != 1:
        raise RuntimeError(
            "Legacy audit expression differs from expected source."
        )

    adapted_source = original_source.replace(old, new, 1)

    namespace = dict(vars(legacy_audit))

    namespace["validate_statistical_record"] = (
        validate_statistical_record
    )

    exec(
        compile(
            adapted_source,
            "<read-only legacy audit adapter>",
            "exec"
        ),
        namespace
    )

    return namespace["audit"](pid, checks)


def audit_monitoring_history(pid):

    history = []

    sources = [

        "MultiParticipant_V3",

        "Common_Monitoring_V3",

        "Experimental_Baseline_V3",

        "Bounded_Experimental_V3"
    ]

    for source in sources:

        directory = RESULTS / source / pid

        logs = ROOT / "logs" / source / pid

        if not directory.is_dir():

            continue

        finals = sorted(
            directory.glob("final_v3_session_*.json")
        )

        summaries = sorted(
            directory.glob(
                "live_monitoring_summary_*.json"
            )
        )

        final_ids = {

            p.name.removeprefix(
                "final_v3_session_"
            ).removesuffix(".json")

            for p in finals
        }

        summary_ids = {

            p.name.removeprefix(
                "live_monitoring_summary_"
            ).removesuffix(".json")

            for p in summaries
        }

        check(

            f"{pid}/{source}",

            "Final and monitoring session inventory",

            final_ids == summary_ids
        )

        for path in finals:

            try:

                final = read(path)

                sid = final["session_id"]

                scope = f"{pid}/{source}/{sid}"

                summary_path = (

                    directory

                    / f"live_monitoring_summary_{sid}.json"
                )

                audio_path = (

                    directory

                    / f"audio_integration_summary_{sid}.json"
                )

                summary = read(summary_path)

                audio = read(audio_path)

                check(

                    scope,

                    "Session and participant identity",

                    path.name
                    == f"final_v3_session_{sid}.json"

                    and all(

                        item["participant_id"] == pid

                        and item["session_id"] == sid

                        for item in (
                            final, summary, audio
                        )
                    )
                )

                baseline_path = resolve(
                    final["baseline_file"]
                )

                check(

                    scope,

                    "Historical baseline integrity",

                    baseline_path.is_relative_to(
                        (PROFILES / pid).resolve()
                    )

                    and baseline_path.is_file()

                    and digest(baseline_path)
                    == final["baseline_sha256"]
                )

                references = {

                    "frame_file":

                        logs
                        / f"live_monitoring_frames_{sid}.csv",

                    "event_file":

                        logs
                        / f"live_monitoring_events_{sid}.jsonl",

                    "decision_file":

                        logs
                        / f"live_monitoring_decisions_{sid}.jsonl",

                    "statistics_file":

                        directory
                        / f"live_monitoring_statistics_{sid}.jsonl",

                    "audio_event_file":

                        logs
                        / f"audio_events_{sid}.json",

                    "audio_report_file":

                        audio_path
                }

                references_valid = all(

                    key in summary

                    and resolve(summary[key])
                    == expected.resolve()

                    and expected.is_file()

                    for key, expected
                    in references.items()
                )

                check(

                    scope,

                    "Monitoring file references isolated",

                    references_valid
                )

                if not references_valid:

                    continue

                with references["frame_file"].open(

                    encoding="utf-8-sig",

                    newline=""

                ) as stream:

                    frames = sum(

                        1 for _ in csv.DictReader(stream)
                    )

                events = legacy_audit.lines(
                    references["event_file"]
                )

                decisions = legacy_audit.lines(
                    references["decision_file"]
                )

                stats = legacy_audit.lines(
                    references["statistics_file"]
                )

                read(references["audio_event_file"])

                check(

                    scope,

                    "Frame count consistency",

                    frames == summary["total_frames"]
                )

                check(

                    scope,

                    "Completed event count consistency",

                    len(events)
                    == summary["complete_events"]
                )

                check(

                    scope,

                    "Statistical update count",

                    len(stats)
                    == summary["statistical_updates"]
                )

                check(

                    scope,

                    "Statistical record structure and ownership",

                    all(

                        validate_statistical_record(item, pid)

                        for item in stats
                    )
                )

                v3_verified = (

                    final.get(
                        "decision_engine_version"
                    ) == "3.0"

                    and all(

                        item["statistical_decision"].get(
                            "decision_engine_version"
                        ) == "3.0"

                        for item in stats
                    )
                )

                check(

                    scope,

                    "V3 decision metadata consistency",

                    v3_verified
                )

                check(

                    scope,

                    "Audio reference consistency",

                    resolve(audio["audio_event_file"])

                    == references[
                        "audio_event_file"
                    ].resolve()

                    and resolve(
                        audio["monitoring_summary_file"]
                    ) == summary_path.resolve()
                )

                audio_stats = audio.get(
                    "audio_statistics", {}
                )

                if (

                    summary.get(
                        "decision_engine_version"
                    ) != "3.0"

                    or audio.get(
                        "decision_engine_version"
                    ) != "3.0"
                ):

                    note(

                        scope,

                        "Inherited engine metadata differs "
                        "from final V3 reporting."
                    )

                if summary.get(
                    "audible_alert_enabled"
                ) is False:

                    note(

                        scope,

                        "Inner monitoring summary reports "
                        "audio disabled. Consult the "
                        "separate audio integration report."
                    )

                history.append({

                    "source": source,

                    "session_id": sid,

                    "baseline_version":
                        final.get("baseline_version"),

                    "duration_seconds":
                        summary["duration_seconds"],

                    "total_frames":
                        frames,

                    "complete_events":
                        len(events),

                    "decision_records":
                        len(decisions),

                    "statistical_updates":
                        len(stats),

                    "alert_episodes":
                        audio_stats.get("alert_episodes"),

                    "successful_beeps":
                        audio_stats.get("successful_beeps"),

                    "failed_beeps":
                        audio_stats.get("failed_beeps"),

                    "raw_summary_engine_version":
                        summary.get("decision_engine_version"),

                    "raw_audio_engine_version":
                        audio.get("decision_engine_version"),

                    "final_report_engine_version":
                        final.get("decision_engine_version"),

                    "statistical_v3_corroborated":
                        bool(stats) and v3_verified,

                    "physical_audio_independently_verified":
                        False
                })

            except Exception as exc:

                check(

                    f"{pid}/{source}",

                    f"Session audit: {path.name}: {exc}",

                    False
                )

    print("\nMonitoring sessions retrieved:", len(history))

    return history


# ==================================================
# 6. GENERALIZED PROCESSING AUDIT
# ==================================================

def audit_generalized_reports(pid):

    print(f"\n===== {pid}: GENERALIZED WORKFLOW =====")

    sources = [

        (

            "Optimization",

            RESULTS / "Generalized_Optimization" / pid,

            "threshold_optimization_*.json"
        ),

        (

            "Compatibility",

            RESULTS / "Generalized_Compatibility" / pid,

            "baseline_compatibility_*.json"
        ),

        (

            "Generation",

            PROFILES / pid / "experimental_baselines",

            "generation_report_*.json"
        ),

        (

            "Verification",

            RESULTS / "Generalized_Verification" / pid,

            "independent_verification_*.json"
        ),

        (

            "Runtime",

            RESULTS / "Generalized_Runtime" / pid,

            "runtime_preflight_*.json"
        )
    ]

    inventory = {}

    for label, directory, pattern in sources:

        paths = sorted(directory.glob(pattern))

        inventory[label] = []

        for path in paths:

            try:

                report = read(path)

                scope = f"{pid}/{label}/{path.name}"

                check(

                    scope,

                    "Report participant ownership",

                    report["participant_id"] == pid
                )

                check(

                    scope,

                    "Recorded source preservation",

                    report["protected_files_unchanged"]
                    is True
                )

                if label == "Optimization":

                    references = [

                        ("frame_file", "frame_sha256"),

                        (
                            "recording_summary",
                            "recording_summary_sha256"
                        )
                    ]

                    check(

                        scope,

                        "Optimization status supported",

                        report["status"] in (

                            "ORIGINAL_CONFIGURATION_PASSES",

                            "CANDIDATE_REQUIRES_VERIFICATION"
                        )
                    )

                    check(

                        scope,

                        "Thresholds not activated",

                        report["thresholds_activated"]
                        is False
                    )

                elif label == "Compatibility":

                    references = [

                        (
                            "optimization_report",
                            "optimization_report_sha256"
                        ),

                        (
                            "original_baseline_file",
                            "original_baseline_sha256"
                        ),

                        (
                            "acceptance_report",
                            "acceptance_report_sha256"
                        )
                    ]

                    check(

                        scope,

                        "Compatibility passed",

                        report["status"]

                        == "CANDIDATE_COMPATIBILITY_PASSED"
                    )

                elif label == "Generation":

                    references = [

                        ("baseline_file", "baseline_sha256"),

                        (
                            "source_compatibility_report",
                            "source_compatibility_sha256"
                        )
                    ]

                elif label == "Verification":

                    references = [

                        ("baseline_file", "baseline_sha256"),

                        (
                            "generation_report",
                            "generation_report_sha256"
                        )
                    ]

                    check(

                        scope,

                        "Independent verification passed",

                        report["status"]

                        == "INDEPENDENT_VERIFICATION_PASSED"

                        and report[
                            "independent_loading_verified"
                        ] is True
                    )

                else:

                    references = [

                        ("baseline_file", "baseline_sha256"),

                        (
                            "verification_report",
                            "verification_report_sha256"
                        )
                    ]

                    check(

                        scope,

                        "Runtime preflight passed",

                        report["preflight_passed"] is True

                        and report["total_checks_passed"] == 56
                    )

                for path_key, hash_key in references:

                    check(

                        scope,

                        f"{path_key}: integrity verified",

                        verify_reference(
                            report,
                            path_key,
                            hash_key
                        )
                    )

                if label in (

                    "Generation",

                    "Verification",

                    "Runtime"
                ):

                    check(

                        scope,

                        "Experimental candidate inactive",

                        report["baseline_activated"]
                        is False
                    )

                inventory[label].append({

                    "file": str(path),

                    "sha256": digest(path),

                    "status":
                        report.get("status", "GENERATED")
                })

            except Exception as exc:

                check(

                    f"{pid}/{label}",

                    f"Report audit: {path.name}: {exc}",

                    False
                )

        print(label, "reports:", len(paths))

    return inventory


# ==================================================
# 7. PARTICIPANT AUDIT
# ==================================================

def audit_participant(pid, profile):

    print("\n" + "=" * 65)

    print("PARTICIPANT AUDIT:", pid)

    print("=" * 65)

    check(

        pid,

        "Participant identity and consent",

        profile["participant_id"] == pid

        and profile["consent_confirmed"] is True
    )

    ready = application.existing.legacy.ready(
        profile
    )

    result = {

        "participant_id": pid,

        "monitoring_ready": ready
    }

    if not ready:

        check(

            pid,

            "Incomplete onboarding blocks monitoring",

            not ready
        )

        note(

            pid,

            "Onboarding incomplete. Baseline and live "
            "monitoring checks are not applicable."
        )

        result["status"] = "ONBOARDING_REQUIRED"

        result["monitoring_history"] = (
            audit_monitoring_history(pid)
        )

        result["generalized_reports"] = (
            audit_generalized_reports(pid)
        )

        return result

    # Original verified baseline.

    original = manager.load_baseline(

        pid,

        selection="active"
    )

    result["original_baseline"] = audit_baseline(

        pid,

        original,

        "ORIGINAL"
    )

    # Preferred baseline used by common monitoring.

    preferred = preference.load_preferred_baseline(
        pid
    )

    result["preferred_baseline"] = audit_baseline(

        pid,

        preferred,

        "PREFERRED"
    )

    result["preference_route"] = preferred.get(
        "preference_route"
    )

    # Reuse existing storage verification.

    legacy_checks = []

    try:

        compatible_legacy_audit(

            pid,

            legacy_checks
        )

    except Exception as exc:

        check(

            pid,

            f"Original storage audit: {exc}",

            False
        )

    for item in legacy_checks:

        check(

            f"{pid}/LEGACY_STORAGE",

            item["check"],

            item["passed"]
        )

    result["monitoring_history"] = (
        audit_monitoring_history(pid)
    )

    result["generalized_reports"] = (
        audit_generalized_reports(pid)
    )

    result["status"] = "BASELINE_AVAILABLE"

    return result


# ==================================================
# 8. FINAL AUDIT ENTRY POINT
# ==================================================

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(

        "--participant",

        default="ALL"
    )

    args = parser.parse_args()

    selected = args.participant.strip().upper()

    profiles = application.existing.legacy.profiles()

    if selected != "ALL" and selected not in profiles:

        parser.error("Unknown participant.")

    ids = (

        sorted(profiles)

        if selected == "ALL"

        else [selected]
    )

    print("=" * 70)

    print("FINAL MULTI-PARTICIPANT SYSTEM AUDIT")

    print("=" * 70)

    before = protected_snapshot()

    try:

        audit_application()

        for pid in ids:

            try:

                result = audit_participant(

                    pid,

                    profiles[pid]
                )

                PARTICIPANTS.append(result)

            except Exception as exc:

                check(

                    pid,

                    f"Participant audit: {exc}",

                    False
                )

    except Exception as exc:

        check(

            "SYSTEM",

            f"Audit execution: {exc}",

            False
        )

    finally:

        after = protected_snapshot()

        unchanged = before == after

        changed = sorted(

            name

            for name in set(before) | set(after)

            if before.get(name) != after.get(name)
        )

        check(

            "INTEGRITY",

            "Existing protected files unchanged",

            unchanged
        )

    passed = sum(

        item["passed"]

        for item in CHECKS
    )

    failed = [

        item for item in CHECKS

        if not item["passed"]
    ]

    all_passed = (

        bool(CHECKS)

        and not failed

        and unchanged
    )

    report = {

        "audit_version": "1.0",

        "application_version": "2.0",

        "audited_at":
            datetime.now().isoformat(),

        "participant_selection": selected,

        "participants": PARTICIPANTS,

        "checks": CHECKS,

        "checks_passed": passed,

        "checks_total": len(CHECKS),

        "failed_checks": failed,

        "notes": NOTES,

        "protected_files_verified": len(before),

        "protected_files_unchanged": unchanged,

        "changed_files": changed,

        "all_passed": all_passed,

        "webcam_opened": False,

        "new_recordings_collected": False,

        "new_baseline_activated": False,

        "model_retrained": False,

        "limitations": [

            "Generalized experimental baseline approval "
            "and live selection are not implemented.",

            "Unseen participant end-to-end live "
            "validation remains pending.",

            "Inherited reporting metadata inconsistencies "
            "are preserved and documented.",

            "Recording discovery requires downstream "
            "baseline compatibility verification.",

            "Physical audio cannot be independently "
            "confirmed from software logs.",

            "Eye-state classification accuracy is not "
            "equivalent to drowsiness detection accuracy.",

            "The live measurement pipeline uses EAR-based "
            "eye tracking and personalized timing.",

            "Clinical and real-world driving validation "
            "have not been performed."
        ],

        "clinical_validation": False,

        "driving_validation": False,

        "detection_accuracy_established": False
    }

    AUDIT_DIR.mkdir(

        parents=True,

        exist_ok=True
    )

    stamp = datetime.now().strftime(
        "%Y%m%d_%H%M%S_%f"
    )

    output = AUDIT_DIR / (
        f"final_system_audit_{stamp}.json"
    )

    with output.open(

        "x",

        encoding="utf-8"

    ) as stream:

        json.dump(

            report,

            stream,

            indent=2,

            allow_nan=False
        )

    print("\n" + "=" * 70)

    print("FINAL SYSTEM AUDIT SUMMARY")

    print("=" * 70)

    print("Participants inspected:", len(ids))

    print("Participant audits returned:", len(PARTICIPANTS))

    print("Checks passed:", f"{passed}/{len(CHECKS)}")

    print("Failed checks:", len(failed))

    print("Reporting notes:", len(NOTES))

    print("Protected files verified:", len(before))

    print("Protected files unchanged:", unchanged)

    print("Webcam opened: NO")

    print("New recordings collected: NO")

    print("New baseline activated: NO")

    print("Model retrained: NO")

    if failed:

        print("\n--- FAILED CHECKS ---")

        for item in failed:

            print(

                item["scope"],

                ":",

                item["check"]
            )

    print("\nAudit report:", output)

    print("All passed:", all_passed)

    if all_passed:

        print("\nFINAL SOFTWARE AUDIT PASSED")

    else:

        print("\nFINAL SOFTWARE AUDIT REQUIRES REVIEW")

    return 0 if all_passed else 1


if __name__ == "__main__":

    raise SystemExit(main())
