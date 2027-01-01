"""Final experimental prototype audit and integrity manifest; no camera or source edits."""
import hashlib, json, subprocess, sys, importlib.metadata
from datetime import datetime
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]

def digest(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''): h.update(chunk)
    return h.hexdigest()

def inventory():
    paths=[ROOT/'requirements.txt']
    for name in ('src','models','baseline','logs','results'):
        paths.extend(p for p in (ROOT/name).rglob('*') if p.is_file() and '__pycache__' not in p.parts and p.suffix!='.pyc' and 'Final_Preservation' not in p.parts)
    return {p.relative_to(ROOT).as_posix():digest(p) for p in sorted(set(paths)) if p.is_file()}

def main():
    checks={}
    def check(name,ok):
        checks[name]=bool(ok); print(f'[{"PASS" if ok else "FAIL"}] {name}')
    before=inventory()
    sources=list((ROOT/'src').rglob('*.py'))
    errors=[]
    for p in sources:
        try: compile(p.read_bytes(),str(p),'exec')
        except Exception as e: errors.append(f'{p.name}: {e}')
    check('All source files compile',bool(sources) and not errors)
    check('Requirements file present',(ROOT/'requirements.txt').is_file())
    check('Face landmark model present',(ROOT/'models/face_landmarker.task').is_file())
    packages={}
    for name in ('opencv-python','opencv-contrib-python','mediapipe','numpy','tensorflow','tensorflow-intel'):
        try: packages[name]=importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError: pass
    check('Core package metadata present','mediapipe' in packages and 'numpy' in packages and any(k.startswith('opencv') for k in packages))
    launcher=subprocess.run([sys.executable,str(ROOT/'src/77_participant_system_launcher.py'),'--check'],cwd=ROOT)
    check('Launcher verification',launcher.returncode==0)
    audit_dir=ROOT/'results/Storage_Audit'
    old=set(audit_dir.glob('storage_audit_*.json'))
    audit=subprocess.run([sys.executable,str(ROOT/'src/76_participant_storage_verification.py')],cwd=ROOT)
    new=set(audit_dir.glob('storage_audit_*.json'))-old
    check('Fresh storage audit',audit.returncode==0 and len(new)==1)
    report_path=next(iter(new)) if len(new)==1 else None
    report=json.loads(report_path.read_text(encoding='utf-8')) if report_path else {}
    histories={p['participant_id']:p['live_history'] for p in report.get('participants',[])}
    check('Both participants have verified V3 history',all(any(h.get('verified_engine_version')=='3.0' and h.get('statistical_updates',0)>0 for h in histories.get(pid,[])) for pid in ('P001','P002')))
    check('Storage audit checks passed',report.get('all_passed') is True)
    after=inventory()
    check('Original project files preserved',all(after.get(k)==v for k,v in before.items()))
    check('Only expected audit output added',set(after)-set(before)==({report_path.relative_to(ROOT).as_posix()} if report_path else set()))
    out=ROOT/'results/Final_Preservation'; out.mkdir(parents=True,exist_ok=True)
    stamp=datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    manifest=out/f'integrity_manifest_{stamp}.json'
    with manifest.open('x',encoding='utf-8') as f: json.dump({'algorithm':'SHA-256','files':after,'excluded':['.venv','__pycache__','Final_Preservation','other root files']},f,indent=2)
    check('Manifest matches current project files',json.loads(manifest.read_text(encoding='utf-8'))['files']==inventory())
    final=out/f'final_validation_{stamp}.json'
    result={'status':'EXPERIMENTAL_SOFTWARE_VERIFIED' if all(checks.values()) else 'REVIEW_REQUIRED','checks':checks,'source_errors':errors,'python':sys.version,'packages':packages,'storage_audit':str(report_path) if report_path else None,'storage_audit_sha256':digest(report_path) if report_path else None,'manifest':str(manifest),'manifest_sha256':digest(manifest),'participant_histories':histories,'limitations':['Audio metadata writer retains legacy engine version; audit reconciles V3 without changing raw evidence.','Physical audio playback not independently verified in dynamic sessions.','No event-level ground truth or scientific accuracy established.','Early detection effectiveness and driving safety not established.','P002 experimental calibration approval uses revised exploratory criteria.','Manifest is not a backup; restore and portability not tested.','Not every launcher workflow has been tested end to end.']}
    with final.open('x',encoding='utf-8') as f: json.dump(result,f,indent=2,allow_nan=False)
    print('\n===== FINAL PROJECT VALIDATION SUMMARY =====')
    print('Checks:',sum(checks.values()),'/',len(checks)); print('Source files:',len(sources)); print('Manifest files:',len(after)); print('Participants:',len(histories)); print('Live sessions:',sum(map(len,histories.values()))); print('Original files preserved:',checks['Original project files preserved']); print('Manifest:',manifest); print('Final report:',final); print('Status:',result['status']); print('All passed:',all(checks.values()))
    return 0 if all(checks.values()) else 1
if __name__=='__main__': raise SystemExit(main())


#1