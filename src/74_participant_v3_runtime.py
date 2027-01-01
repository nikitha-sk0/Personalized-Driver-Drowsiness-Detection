"""Participant-specific V3 offline preflight; original modules remain unchanged."""
import argparse
import importlib
import json
import hashlib
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from participant_manager import select_participant, load_participant

PROJECT = Path(__file__).resolve().parents[1]
v2 = importlib.import_module('55_refined_realtime_audio_monitoring')
v3 = importlib.import_module('61_recovery_aware_runtime_integration')
final = importlib.import_module('62_final_recovery_aware_monitoring')
modern = importlib.import_module('73_participant_baseline_loading')
monitoring = v3.monitoring
audio = v3.audio_integration


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_baseline(pid):
    profile = load_participant(pid)
    if pid == 'P001' and not profile.get('baseline_activated', False):
        data = v3.baseline_loader.load_personalized_baseline(pid, verbose=False)
        v2.verify_baseline_provenance(data)
        route = 'LEGACY_V2'
    else:
        data = modern.load_personalized_baseline(pid, verbose=False, require_active=True)
        route = 'DYNAMIC_V2'
    require(data['participant_id'] == pid, 'Baseline identity mismatch')
    require(data['baseline']['baseline_version'] == '2.0', 'Baseline version mismatch')
    require(len(data['statistics']) == 8, 'Expected eight parameters')
    require(digest(data['baseline_path']) == data['baseline_sha256'], 'Baseline hash mismatch')
    config = data['configuration']
    require(config['detector_version'] == '50_refined_blink_detector' or
            (config['detector_version'] == '2.0' and config.get('detector_source') == '50_refined_blink_detector'),
            'Detector provenance mismatch')
    require(0 < config['closed_threshold'] < config['open_threshold'], 'Invalid thresholds')
    return data, route


@contextmanager
def runtime(data):
    pid = data['participant_id']
    logs = PROJECT / 'logs' / 'MultiParticipant_V3' / pid
    results = PROJECT / 'results' / 'MultiParticipant_V3' / pid
    changes = [(v3, 'PARTICIPANT_ID', pid), (final, 'PARTICIPANT_ID', pid),
               (monitoring, 'PARTICIPANT_ID', pid), (audio, 'PARTICIPANT_ID', pid),
               (v3, 'LOGS', logs), (v3, 'RESULTS', results),
               (final, 'LOGS', logs), (final, 'RESULTS', results)]
    saved = [(module, name, getattr(module, name)) for module, name, _ in changes]
    old_baseline, old_window = v3.ACTIVE_BASELINE, v3.ACTIVE_WINDOW
    try:
        for module, name, value in changes:
            setattr(module, name, value)
        with v2.configure_final_runtime():
            require(monitoring.BlinkDetector is v2.refined_detector.BlinkDetector, 'Detector connection failed')
            require(monitoring.DecisionEngine is v2.decision_module.DecisionEngine, 'V2 engine connection failed')
            require(monitoring.ContinuousClosureMonitor is v2.decision_module.ContinuousClosureMonitor, 'Closure monitor connection failed')
            require(v2.audio_module.AUDIO_MODULE_VERSION == '1.0', 'Audio module version mismatch')
            v2.test_refined_detector(data)
            v2.test_baseline_comparison(data)
            extra = [(monitoring, 'ObservationWindow', v3.RecoveryObservationWindow),
                     (monitoring, 'DecisionEngine', v3.RecoveryAudioDecisionEngine),
                     (monitoring, 'LOGS', logs), (monitoring, 'RESULTS', results),
                     (monitoring, 'WINDOW_NAME', f'Recovery-Aware V3 - {pid}'),
                     (audio, 'AudioEnabledDecisionEngine', v3.RecoveryAudioDecisionEngine),
                     (audio, 'AUDIO_LOGS', logs), (audio, 'AUDIO_RESULTS', results)]
            extra_saved = [(m, n, getattr(m, n)) for m, n, _ in extra]
            try:
                v3.ACTIVE_BASELINE, v3.ACTIVE_WINDOW = data, None
                for m, n, value in extra:
                    setattr(m, n, value)
                yield results
            finally:
                for m, n, value in reversed(extra_saved):
                    setattr(m, n, value)
    finally:
        v3.ACTIVE_BASELINE, v3.ACTIVE_WINDOW = old_baseline, old_window
        for m, n, value in reversed(saved):
            setattr(m, n, value)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--participant')
    args = parser.parse_args()
    pid = load_participant(args.participant)['participant_id'] if args.participant else select_participant()[0]
    data, route = load_baseline(pid)
    protected = {p: digest(p) for p in (PROJECT / 'src').glob('*.py')}
    for p in (PROJECT / 'baseline' / 'profiles').rglob('*'):
        if p.is_file():
            protected[p] = digest(p)
    protected[Path(data['baseline_path'])] = data['baseline_sha256']
    for p, h in data.get('protected_files', {}).items():
        protected[Path(p)] = h
    refs = [(m, n, getattr(m, n)) for m, names in [(monitoring, ['DecisionEngine','ObservationWindow','BlinkDetector','LOGS','RESULTS','PARTICIPANT_ID','load_personalized_baseline']), (audio,['AudioEnabledDecisionEngine','AUDIO_LOGS','AUDIO_RESULTS','PARTICIPANT_ID']), (v3,['ACTIVE_BASELINE','ACTIVE_WINDOW','PARTICIPANT_ID','LOGS','RESULTS'])] for n in names]
    with runtime(data) as results:
        runtime_checks = final.verify_live_runtime(data)
        adapter_checks = v3.run_preflight(data)
        require(all(c['passed'] for c in adapter_checks), 'V3 adapter checks failed')
    unchanged = all(p.is_file() and digest(p) == h for p,h in protected.items())
    restored = all(getattr(m,n) is value for m,n,value in refs)
    require(unchanged and restored, 'Integrity or restoration failed')
    results.mkdir(parents=True, exist_ok=True)
    report = dict(participant_id=pid, loader_route=route, baseline_sha256=data['baseline_sha256'], system_version='3.0', runtime_checks=runtime_checks, adapter_checks=adapter_checks, detector_smoke_test_passed=True, reference_comparison_passed=True, protected_files_unchanged=unchanged, original_runtime_restored=restored, preflight_passed=True, live_runtime_verified=False, clinical_validation=False, driving_validation=False)
    path = results / ('dynamic_v3_preflight_' + datetime.now().strftime('%Y%m%d_%H%M%S_%f') + '.json')
    with path.open('x', encoding='utf-8') as f:
        json.dump(report,f,indent=2,allow_nan=False)
    print('\n===== DYNAMIC V3 PREFLIGHT SUMMARY =====')
    print('Participant:',pid, '| Loader:',route)
    print('Runtime checks:',sum(runtime_checks.values()),'/',len(runtime_checks))
    print('Adapter checks:',sum(c['passed'] for c in adapter_checks),'/',len(adapter_checks))
    print('Detector and baseline comparison: PASS')
    print('Protected files unchanged:',unchanged)
    print('Original runtime restored:',restored)
    print('Webcam opened: False | Physical audio played: False')
    print('Report:',path)
    print('DYNAMIC V3 PREFLIGHT PASSED')


if __name__ == '__main__':
    main()
