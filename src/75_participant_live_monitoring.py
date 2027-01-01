"""Stationary experimental V3 monitoring, using the tested Program 74 runtime."""
import argparse
import ast
import importlib
import inspect
import json
import textwrap
from contextlib import contextmanager
from pathlib import Path

runtime = importlib.import_module('74_participant_v3_runtime')
from participant_manager import load_participant, select_participant, get_participant_paths


@contextmanager
def correct_profile_paths():
    # Adapt only the exact legacy profile-path assignment, in memory.
    # Refuse unfamiliar source rather than silently changing other logic.
    saved = []
    try:
        for module, name in [(runtime.monitoring, 'run_live'),
                             (runtime.audio, 'run_audio_live')]:
            original = getattr(module, name)
            tree = ast.parse(textwrap.dedent(inspect.getsource(original)))
            expected = ast.dump(ast.parse('profile_path = baseline_path.parent / "profile.json"').body[0], include_attributes=False)
            matches = [node for node in ast.walk(tree) if isinstance(node, ast.Assign) and ast.dump(node, include_attributes=False) == expected]
            runtime.require(len(matches) == 1, f'Unexpected profile path source in {name}')
            matches[0].value = ast.parse('Path(baseline["participant_profile_path"])', mode='eval').body
            ast.fix_missing_locations(tree)
            namespace = {}
            exec(compile(tree, inspect.getsourcefile(original), 'exec'), module.__dict__, namespace)
            saved.append((module, name, original))
            setattr(module, name, namespace[name])
        yield
    finally:
        for module, name, original in reversed(saved):
            setattr(module, name, original)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--participant')
    parser.add_argument('--duration', type=int, default=360)
    parser.add_argument('--camera', type=int, default=0)
    parser.add_argument('--mode', choices=['check', 'live'], default='check')
    args = parser.parse_args()
    runtime.require(330 <= args.duration <= 900, 'Use 330–900 seconds for this stationary test.')
    pid = load_participant(args.participant)['participant_id'] if args.participant else select_participant()[0]
    data, route = runtime.load_baseline(pid)
    data = dict(data)
    profile_path = get_participant_paths(pid)['profile_path'].resolve()
    runtime.require(profile_path.is_file() and json.loads(profile_path.read_text(encoding='utf-8-sig')) == data['profile'], 'Profile identity mismatch')
    data['participant_profile_path'] = str(profile_path)
    protected = {p: runtime.digest(p) for p in (runtime.PROJECT / 'src').glob('*.py')}
    for p in (runtime.PROJECT / 'baseline').rglob('*'):
        if p.is_file():
            protected[p] = runtime.digest(p)
    for p, h in data.get('protected_files', {}).items():
        protected[Path(p)] = h
    protected[Path(data['baseline_path'])] = data['baseline_sha256']
    original_functions = (runtime.monitoring.run_live, runtime.audio.run_audio_live)
    report = None
    try:
        with runtime.runtime(data) as results, correct_profile_paths():
            checks = runtime.final.verify_live_runtime(data)
            adapters = runtime.v3.run_preflight(data)
            runtime.require(all(c['passed'] for c in adapters), 'Adapter checks failed')
            print('Participant profile:', profile_path)
            print('Participant baseline:', data['baseline_path'])
            print('Loader:', route)
            if args.mode == 'live':
                print('Stationary, awake, experimental test only. Do not drive or deliberately induce fatigue.')
                if input(f'Confirm you are participant {pid}, consent to monitoring, and are seated safely. Type YES: ').strip() == 'YES':
                    report = runtime.final.run_live(data, args.duration, args.camera, protected)
                else:
                    print('Live test cancelled.')
    finally:
        unchanged = all(p.is_file() and runtime.digest(p) == h for p, h in protected.items())
        restored = (runtime.monitoring.run_live, runtime.audio.run_audio_live) == original_functions
        print('\n===== DYNAMIC LIVE VERIFICATION SUMMARY =====')
        print('Participant:', pid)
        print('Protected files unchanged:', unchanged)
        print('Original live functions restored:', restored)
        runtime.require(unchanged and restored, 'Integrity or restoration failed')
    print('Runtime checks:', sum(checks.values()), '/', len(checks))
    print('Adapter checks:', sum(c['passed'] for c in adapters), '/', len(adapters))
    print('Profile path adapter: PASS')
    print('Live session completed:', bool(report and report['live_execution_completed']))
    if report:
        print('Valid frames:', report['valid_frames'])
        print('Statistics verification:', report['statistics_verification'])
        print('Audio worker shutdown:', report['audio_report']['audio_worker_shutdown_successful'])
        print('Physical audio heard: Not independently verified')
    print('Clinical validation: False | Driving validation: False')


if __name__ == '__main__':
    main()
