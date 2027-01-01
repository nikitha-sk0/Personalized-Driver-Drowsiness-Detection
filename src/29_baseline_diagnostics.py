import csv, json, math, statistics
from pathlib import Path
from collections import Counter

ROOT = Path(__file__).resolve().parent.parent
SESSION = '20261209_165508_620706'
logs = ROOT / 'logs'
meta = json.loads((logs / f'synchronized_session_{SESSION}.json').read_text(encoding='utf-8'))
with (logs / meta['frame_file']).open(newline='', encoding='utf-8') as f:
    frames = list(csv.DictReader(f))
with (logs / meta['event_file']).open(newline='', encoding='utf-8') as f:
    events = list(csv.DictReader(f))
assert meta['session_id'] == SESSION and all(r['session_id'] == SESSION for r in frames)
assert len(frames) == meta['total_frames'] and len(events) == meta['complete_events']
assert frames and all(int(r['frame_number']) == i for i,r in enumerate(frames,1))
lo, hi = meta['closed_threshold'], meta['open_threshold']
target = meta['target_duration_seconds']
max_gap = meta['max_frame_gap_seconds']
def valid(r):
    return r['valid_measurement'] == '1' and r['face_count'] == '1' and bool(r['average_ear']) and math.isfinite(float(r['average_ear']))
def zone(r):
    if not valid(r): return 'INVALID'
    x = float(r['average_ear'])
    return 'OPEN' if x >= hi else 'CLOSED' if x <= lo else 'BETWEEN'
state_time, zone_time, transitions = Counter(), Counter(), Counter()
coverage = 0.0
repeats = gaps = comparable = 0
intervals = []
for a,b in zip(frames, frames[1:]):
    t,u = float(a['timestamp_seconds']), float(b['timestamp_seconds'])
    dt = u-t
    if dt <= 0: raise ValueError('Non-increasing timestamps')
    if dt > max_gap:
        gaps += 1
        continue
    if not (valid(a) and valid(b)): continue
    dt = max(0, min(u,target)-max(t,0))
    coverage += dt
    intervals.append(u-t)
    state_time[a['current_state']] += dt
    zone_time[zone(a)] += dt
    comparable += 1
    repeats += float(a['average_ear']) == float(b['average_ear'])
    if a['current_state'] != b['current_state']:
        transitions[a['current_state']+' -> '+b['current_state']] += 1
median_dt = statistics.median(intervals) if intervals else None
flags = []
classes = Counter()
invalid_events = []
for e in events:
    t1,t2,t3,t4 = (float(e[k]) for k in ('start_time','closed_start','reopening_start','end_time'))
    c,d,r,total = (float(e[k]) for k in ('closing_time','closed_eye_time','reopening_time','blink_duration'))
    if not (0 <= t1 <= t2 <= t3 <= t4 <= meta['duration_seconds'] and t4 > t1 and all(abs(a-b)<=1e-5 for a,b in zip((c,d,r,total),(t2-t1,t3-t2,t4-t3,t4-t1)))):
        invalid_events.append(e['event_id'])
    classes['short' if d<.5 else 'extended' if d<1 else 'prolonged'] += 1
    reasons=[]
    if c>.5: reasons.append('closing > 0.5 s')
    if r>.5: reasons.append('reopening > 0.5 s')
    if total>1: reasons.append('total > 1 s')
    if median_dt is not None and d<median_dt: reasons.append('closed duration below median frame interval')
    if reasons: flags.append({'event_id':e['event_id'],'closing':c,'closed':d,'reopening':r,'total':total,'flags':reasons})
report = dict(session_id=SESSION, frame_count=len(frames), valid_frames=sum(map(valid,frames)), first_frame_seconds=float(frames[0]['timestamp_seconds']), last_frame_seconds=float(frames[-1]['timestamp_seconds']), valid_time_seconds=coverage, valid_time_coverage_percent=100*coverage/target, large_gaps=gaps, median_frame_interval_seconds=median_dt, identical_ear_pairs=repeats, comparable_pairs=comparable, identical_ear_pair_percent=100*repeats/comparable if comparable else None, state_time_seconds=dict(state_time), ear_zone_time_seconds=dict(zone_time), state_transitions=dict(transitions), event_classes=dict(classes), invalid_event_ids=invalid_events, flagged_events=flags, rejected_event_count=meta['rejected_events'], baseline_accepted=False)
out=ROOT/'results'/f'baseline_diagnostics_{SESSION}.json'
out.parent.mkdir(exist_ok=True)
out.write_text(json.dumps(report,indent=2),encoding='utf-8')
print(json.dumps(report,indent=2))
print('\nReport saved:',out)

#python src/29_baseline_diagnostics.py