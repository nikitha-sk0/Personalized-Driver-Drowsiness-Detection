"""Read-only participant audit; corrected metadata is written to a separate report."""
import argparse, csv, hashlib, importlib, json, re
from pathlib import Path
from datetime import datetime
ROOT = Path(__file__).resolve().parents[1]
PROFILES = ROOT / 'baseline/profiles'
FEATURES = set('blink_duration eye_closing_time eye_reopening_time closed_eye_time long_closure_count blink_rate blink_variability perclos'.split())

def read(p):
    return json.loads(p.read_text(encoding='utf-8-sig'))
def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
def lines(p):
    return [json.loads(x) for x in p.read_text(encoding='utf-8-sig').splitlines() if x.strip()]
def resolve(s):
    p = Path(s)
    return (p if p.is_absolute() else ROOT / p).resolve()
def snapshot():
    return {str(p):digest(p) for d in ('baseline','logs','results','src') for p in (ROOT/d).rglob('*') if p.is_file() and '__pycache__' not in p.parts and p.suffix != '.pyc'}

def audit(pid, checks):
    def check(name, ok):
        checks.append({'participant_id':pid,'check':name,'passed':bool(ok)})
        print(f'[{"PASS" if ok else "FAIL"}] {pid}: {name}')
    profile = read(PROFILES/pid/'profile.json')
    check('Profile identity and consent',profile['participant_id']==pid and profile['consent_confirmed'] is True)
    runtime = importlib.import_module('74_participant_v3_runtime')
    data, route = runtime.load_baseline(pid)
    check('Existing baseline loader and provenance',data['participant_id']==pid and digest(Path(data['baseline_path']))==data['baseline_sha256'])
    cal=resolve(profile['calibration_file'])
    check('Calibration reference exists',cal.is_file())
    if route=='DYNAMIC_V2':
        check('Calibration ownership',cal.is_relative_to(PROFILES/pid/'calibration') and read(cal)['participant_id']==pid)
        accepted=set(profile['session_ids'])
        found={p.name:read(p/'session_metadata.json') for p in (PROFILES/pid/'sessions').iterdir() if p.is_dir() and (p/'session_metadata.json').is_file()}
        check('Accepted session inventory',len(accepted)==profile['required_sessions'] and accepted<=found.keys())
        check('Session ownership',all(v['participant_id']==pid and v['session_id']==k for k,v in found.items()))
        check('Accepted session completion',all(found[k]['preliminary_quality_passed'] is True for k in accepted))
        print('Accepted:',sorted(accepted),'Excluded:',sorted(found.keys()-accepted))
    else:
        print('Legacy calibration/session provenance checked through existing loader; no relocation.')
    r=ROOT/'results/MultiParticipant_V3'/pid
    l=ROOT/'logs/MultiParticipant_V3'/pid
    preflights=list(r.glob('dynamic_v3_preflight_*.json'))
    check('Offline report ownership',bool(preflights) and all(read(p)['participant_id']==pid for p in preflights))
    history=[]
    finals=sorted(r.glob('final_v3_session_*.json'))
    for f in finals:
        final=read(f); sid=final['session_id']
        check('Final report identity '+sid,final['participant_id']==pid and f.name==f'final_v3_session_{sid}.json')
        summary=read(r/f'live_monitoring_summary_{sid}.json'); audio=read(r/f'audio_integration_summary_{sid}.json')
        check('Summary and audio ownership '+sid,all(x['participant_id']==pid and x['session_id']==sid for x in (summary,audio)))
        refs={'frame_file':l/f'live_monitoring_frames_{sid}.csv','event_file':l/f'live_monitoring_events_{sid}.jsonl','decision_file':l/f'live_monitoring_decisions_{sid}.jsonl','statistics_file':r/f'live_monitoring_statistics_{sid}.jsonl','audio_event_file':l/f'audio_events_{sid}.json','audio_report_file':r/f'audio_integration_summary_{sid}.json'}
        check('All six summary references isolated '+sid,all(resolve(summary[k])==p.resolve() and p.is_file() for k,p in refs.items()))
        check('Final baseline ownership and hash '+sid,resolve(final['baseline_file']).is_relative_to(PROFILES/pid) and digest(resolve(final['baseline_file']))==final['baseline_sha256'])
        stats=lines(refs['statistics_file']); events=lines(refs['event_file']); decisions=lines(refs['decision_file']); read(refs['audio_event_file'])
        with refs['frame_file'].open(encoding='utf-8-sig',newline='') as stream:
            frames=sum(1 for _ in csv.DictReader(stream))
        check('Frame and event counts '+sid,frames==summary['total_frames'] and len(events)==summary['complete_events'])
        check('Statistics count and ownership '+sid,len(stats)==summary['statistical_updates'] and all(x['comparison']['participant_id']==pid and set(x['window_result']['features'])==FEATURES for x in stats))
        v3=bool(stats) and final['decision_engine_version']=='3.0' and all(x['statistical_decision']['decision_engine_version']=='3.0' for x in stats)
        check('V3 metadata corroboration '+sid,v3)
        check('Audio references '+sid,resolve(audio['audio_event_file'])==refs['audio_event_file'].resolve() and resolve(audio['monitoring_summary_file'])==(r/f'live_monitoring_summary_{sid}.json').resolve())
        history.append({'session_id':sid,'duration_seconds':summary['duration_seconds'],'frames':frames,'events':len(events),'decision_records':len(decisions),'statistical_updates':len(stats),'raw_summary_engine_version':summary.get('decision_engine_version'),'raw_audio_engine_version':audio.get('decision_engine_version'),'verified_engine_version':'3.0' if v3 else None,'audio_integration_version':audio.get('integration_version'),'source_hashes':{str(p.relative_to(ROOT)):digest(p) for p in [f,r/f'live_monitoring_summary_{sid}.json',*refs.values()]}})
        print('Retrieved session:',sid,'frames:',frames,'statistics:',len(stats),'verified engine:',history[-1]['verified_engine_version'])
    check('No orphan live summaries',len(finals)==len(list(r.glob('live_monitoring_summary_*.json'))))
    if not history: print('No dynamic live sessions recorded; not a failure.')
    return {'participant_id':pid,'loader':route,'baseline_path':str(data['baseline_path']),'live_history':history}

def main():
    parser=argparse.ArgumentParser(); parser.add_argument('--participant',default='ALL'); args=parser.parse_args()
    pid=args.participant.upper(); ids=sorted(p.name for p in PROFILES.iterdir() if p.is_dir() and re.fullmatch(r'P\d{3,}',p.name) and (p/'profile.json').is_file())
    if pid!='ALL' and pid not in ids: parser.error('Unknown participant')
    before=snapshot(); checks=[]; histories=[]
    for p in ids if pid=='ALL' else [pid]:
        try: histories.append(audit(p,checks))
        except Exception as e:
            checks.append({'participant_id':p,'check':str(e),'passed':False}); print('[FAIL]',p,repr(e))
    unchanged=before==snapshot(); passed=sum(x['passed'] for x in checks)
    report={'checks':checks,'participants':histories,'protected_files_unchanged':unchanged,'all_passed':bool(checks) and passed==len(checks) and unchanged,'clinical_validation':False,'metadata_policy':'Corrected retrieval view only; original reports and future runtime writers unchanged.'}
    out=ROOT/'results'/'Storage_Audit'; out.mkdir(exist_ok=True); path=out/f'storage_audit_{datetime.now():%Y%m%d_%H%M%S_%f}.json'
    with path.open('x',encoding='utf-8') as f: json.dump(report,f,indent=2,allow_nan=False)
    print('\n===== STORAGE VERIFICATION SUMMARY ====='); print('Participants:',len(histories)); print('Checks:',passed,'/',len(checks)); print('Protected files unchanged:',unchanged); print('Live sessions retrieved:',sum(len(h['live_history']) for h in histories)); print('Report:',path); print('All passed:',report['all_passed'])
    return 0 if report['all_passed'] else 1
if __name__=='__main__': raise SystemExit(main())
