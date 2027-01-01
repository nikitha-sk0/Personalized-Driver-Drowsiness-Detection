"""Interactive launcher for the existing multi-participant prototype."""
import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / 'src'
PROFILES = ROOT / 'baseline' / 'profiles'
PROGRAMS = {
 24:'24_participant_profile.py',
 63:'63_participant_ear_calibration.py',
 64:'64_participant_calibration_linking.py',
 65:'65_participant_controlled_recording.py',
 66:'66_participant_controlled_validation.py',
 67:'67_participant_threshold_analysis.py',
 68:'68_participant_calibration_readiness.py',
 69:'69_participant_baseline_approval.py',
 70:'70_participant_baseline_recording.py',
 71:'71_participant_baseline_quality.py',
 72:'72_participant_baseline_generation.py',
 73:'73_participant_baseline_loading.py',
 74:'74_participant_v3_runtime.py',
 75:'75_participant_live_monitoring.py',
 76:'76_participant_storage_verification.py',
}

def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))

def profiles():
    result = {}
    for path in sorted(PROFILES.glob('*/profile.json')):
        pid = path.parent.name
        if not re.fullmatch(r'P[0-9]{3,}', pid):
            continue
        try:
            p = read(path)
            if p.get('participant_id') != pid or p.get('consent_confirmed') is not True:
                raise ValueError('Identity or consent invalid')
            result[pid] = p
        except (OSError, ValueError, AttributeError) as exc:
            print(f'[SKIPPED] {pid}: {exc}')
    return result

def show_profiles():
    data = profiles()
    for pid, p in data.items():
        print(f"{pid}: calibration={p.get('calibration_status')}, baseline={p.get('baseline_status')}, accepted sessions={p.get('completed_sessions',0)}/{p.get('required_sessions',3)}")
    if not data:
        print('No valid registered participants.')
    return data

def select():
    data = show_profiles()
    pid = input('Participant ID (blank to cancel): ').strip().upper()
    if not pid:
        return None
    if pid not in data:
        print('Invalid or unregistered participant.')
        return None
    return pid

def ready(p):
    return p.get('baseline_status') == 'GENERATED_PROVISIONAL' and bool(p.get('baseline_file')) and (p.get('baseline_activated') is True or p.get('participant_id') == 'P001')

def run(number, *args, interactive_selection=False):
    path = SRC / PROGRAMS[number]
    if not path.is_file():
        print('Missing program:', path)
        return False
    if interactive_selection:
        print('Select the intended participant again in the existing program. Its own validation and consent checks remain authoritative.')
    try:
        code = subprocess.run([sys.executable, str(path), *args], cwd=ROOT).returncode
    except (OSError, KeyboardInterrupt) as exc:
        print('Program interrupted or unavailable:', exc)
        return False
    print(f'Program {number} exit code: {code}. Review its own outcome before proceeding.')
    return code == 0

def history(pid):
    directory = ROOT / 'results' / 'MultiParticipant_V3' / pid
    count = 0
    for path in sorted(directory.glob('final_v3_session_*.json')):
        try:
            d = read(path)
            sid = d['session_id']
            if d['participant_id'] != pid or path.name != f'final_v3_session_{sid}.json':
                raise ValueError('Report ownership mismatch')
            s = read(directory / f'live_monitoring_summary_{sid}.json')
            if s['participant_id'] != pid or s['session_id'] != sid:
                raise ValueError('Summary ownership mismatch')
            print(f"{sid}: duration={s.get('duration_seconds')}s, frames={s.get('total_frames')}, updates={s.get('statistical_updates')}, final engine={d.get('decision_engine_version')}")
            count += 1
        except (OSError, ValueError, KeyError) as exc:
            print(f'[SKIPPED] {path.name}: {exc}')
    print('Dynamic live sessions:', count)
    print('Legacy history is preserved separately; this view lists dynamic V3 sessions only.')

def check():
    checks = []
    for n, name in PROGRAMS.items():
        try:
            compile((SRC/name).read_bytes(), name, 'exec')
            ok = True
        except (OSError, SyntaxError) as exc:
            print(exc)
            ok = False
        checks.append((f'Program {n} exists and compiles',ok))
    data = profiles()
    checks += [('Profiles directory exists',PROFILES.is_dir()),('Registered profiles readable',bool(data)),('Active baseline readiness predicate',ready({'participant_id':'P002','baseline_status':'GENERATED_PROVISIONAL','baseline_file':'x','baseline_activated':True})),('Pending baseline blocked',not ready({'participant_id':'P002','baseline_status':'PENDING'})),('Unactivated dynamic baseline blocked',not ready({'participant_id':'P002','baseline_status':'GENERATED_PROVISIONAL','baseline_file':'x'}))]
    for label, ok in checks:
        print(f'[{"PASS" if ok else "FAIL"}] {label}')
    show_profiles()
    print('\n===== LAUNCHER VERIFICATION SUMMARY =====')
    print('Checks:',sum(ok for _,ok in checks),'/',len(checks))
    print('All passed:',all(ok for _,ok in checks))
    print('Webcam opened: False\nParticipant files modified: False')
    print('Child program execution and interactive workflows are not tested by this check.')
    return all(ok for _,ok in checks)

MENU = '''
PERSONALIZED DROWSINESS DETECTION SYSTEM — V3
1. Register participant
2. List participants
3. View participant status
4. Calibration (record / link)
5. Controlled validation and experimental approval
6. Record baseline session
7. Verify baseline quality
8. Generate / activate baseline
9. Start live monitoring
10. View dynamic monitoring history
11. Run storage audit
12. Offline runtime preflight
0. Exit
'''

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--check', action='store_true')
    args = parser.parse_args()
    if args.check:
        return 0 if check() else 1
    while True:
        print(MENU)
        choice = input('Choice: ').strip()
        if choice == '0':
            return 0
        if choice == '1':
            run(24)
        elif choice == '2':
            show_profiles()
        elif choice == '3':
            pid = select()
            if pid:
                print(json.dumps(profiles()[pid],indent=2))
        elif choice in ('4','5','6','7','8'):
            # Existing programs own participant selection and state validation.
            options = {'4':{'1':63,'2':64},'5':{'1':65,'2':66,'3':67,'4':68,'5':69},'6':{'1':70},'7':{'1':71},'8':{'1':72,'2':73}}[choice]
            labels = {'4':'1 Record calibration; 2 Link calibration','5':'1 Record controlled test; 2 Validate; 3 Threshold analysis; 4 Readiness; 5 Approve experimental baseline','6':'1 Record baseline session','7':'1 Verify and accept baseline sessions','8':'1 Generate baseline; 2 Independently verify and activate'}
            print(labels[choice])
            n = options.get(input('Step (blank to cancel): ').strip())
            if n:
                run(n,*(['--mode','record'] if n==70 else []),interactive_selection=True)
        elif choice in ('9','10','12'):
            pid = select()
            if not pid:
                continue
            if choice == '10':
                history(pid)
            elif not ready(profiles()[pid]):
                print('Baseline not ready. Complete calibration and baseline activation first.')
            elif choice == '12':
                run(74,'--participant',pid)
            else:
                print('Stationary experimental demonstration only; not for driving.')
                raw = input('Duration seconds [360]: ').strip() or '360'
                if not raw.isdigit() or not 330 <= int(raw) <= 900:
                    print('Duration must be 330–900 seconds.')
                    continue
                run(75,'--participant',pid,'--mode','live','--duration',raw)
        elif choice == '11':
            print('Audit requires verified baselines and existing offline preflight reports.')
            pid = input('Participant ID or ALL [ALL]: ').strip().upper() or 'ALL'
            if pid != 'ALL' and pid not in profiles():
                print('Unknown participant.')
            else:
                run(76,'--participant',pid)
        else:
            print('Invalid choice.')

if __name__ == '__main__':
    try:
        sys.exit(main())
    except (KeyboardInterrupt, EOFError):
        print('\nLauncher closed.')


#python .\src\77_participant_system_launcher.py