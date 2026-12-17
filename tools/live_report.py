"""Offline view of one board recording, including optionally marked attempts."""
import csv, json, sys
from collections import Counter
from pathlib import Path


def report(path):
    counts = Counter()
    rows = []
    dropped = None
    for file in ['session.jsonl','game.jsonl']:
        if not (path/file).exists():
            if file == 'session.jsonl':
                raise FileNotFoundError(path/file)
            continue
        with (path/file).open(encoding='utf8') as fp:
            for line in fp:
                try:
                    r = json.loads(line)
                except ValueError:
                    counts['bad_lines'] += 1
                    continue
                kind = r['event']
                counts[kind] += 1
                if kind == 'packet':
                    counts['emg_samples' if r['kind']==16 else 'imu_samples'] += r['count']
                elif kind == 'end':
                    dropped = r['dropped']
                else:
                    rows.append(r)
    rows.sort(key=lambda r:r['unix_ms'])
    traces=[r for r in rows if r['event']=='inference']
    stages = Counter(r.get("stage", "legacy") for r in traces)
    evaluated = [r for r in traces if r.get("stage") in ("scored", "expired")
                 or ("stage" not in r and r.get("scores"))]
    def latency(k, source=traces):
        vals=sorted(r[k] for r in source if k in r)
        return [vals[int(p*(len(vals)-1))] for p in (.5,.95,1)] if vals else []
    stats=dict(events=dict(counts), stages=dict(stages), network_ms_p50_p95_max=latency("compute_ms", evaluated),dropped=dropped,wait_ms_p50_p95_max=latency('wait_ms'),
               compute_ms_p50_p95_max=latency('compute_ms'),
               resets=dict(Counter(r.get('cause') for r in rows if r['event'] in ('pipeline_reset','stream_reset'))),
               warmup_frames=sum(r.get('frames',48)<48 for r in traces),
               stale_proposals=sum(bool(r.get('proposal')) and r['wait_ms']+r['compute_ms']>120 for r in traces))
    with (path/'timeline.csv').open('w',newline='',encoding='utf-8-sig') as fp:
        w=csv.writer(fp)
        w.writerow(['unix_ms','event','details'])
        for r in rows:
            w.writerow([r['unix_ms'],r['event'],json.dumps(r,ensure_ascii=False)])
    marks=[r for r in rows if r['event']=='mark']
    with (path/'attempts.csv').open('w',newline='',encoding='utf-8-sig') as fp:
        w=csv.writer(fp)
        w.writerow('unix_ms intent peak_single peak_double gesture dispatch browser_down game_effect warnings'.split())
        for i,m in enumerate(marks):
            t=m['unix_ms']
            end=min(t+1500,marks[i+1]['unix_ms']-150 if i+1<len(marks) else t+1500)
            part=[r for r in rows if t-150<=r['unix_ms']<end]
            def peak(j):
                return max((round(p[j],3) for r in part for p in (r.get('scores') or [])),default='')
            w.writerow([t,m['label'],peak(1),peak(2),
                ' '.join(r['label'] for r in part if r['event']=='gesture'),
                ' '.join(str(r['button'])+'x'+str(r['count']) for r in part if r['event']=='click_dispatch' and r.get('native')),
                ' '.join(str(r['button']) for r in part if r['event']=='down'),
                ' '.join(r['event']+'-'+str(r.get('object','')) for r in part if r['event'] in ('scan','unlock','thermal','grab','release','recycled','zoom','ignored')),
                ' '.join(r.get('cause',r['event']) for r in part if r['event'] in ('pipeline_reset','stream_reset','click_blocked','operation_cooldown','dispatch_failed'))])
    (path/'summary.json').write_text(json.dumps(stats,indent=2,ensure_ascii=False),encoding='utf8')
    print(path.resolve(),stats)
    missing = [key for key in ("packet", "inference", "ready") if not counts[key]]
    if missing:
        print("WARNING: missing events:", ", ".join(missing), "- verify stream/model/game")
    if counts["bad_lines"]:
        print("WARNING: unreadable records:", counts["bad_lines"])
    if dropped != 0:
        print("Incomplete recording or still running")
    if not marks:
        print("No manual marks. Recall unknown.")
    return stats


if __name__=='__main__':
    path = Path(sys.argv[1])
    if "--export" in sys.argv and sys.platform.startswith("linux"):
        import fcntl
        with (path / "session.jsonl").open("rb") as fp:
            try:
                fcntl.flock(fp, fcntl.LOCK_SH | fcntl.LOCK_NB)
            except BlockingIOError:
                sys.exit("Recording still active. Stop the model with Ctrl+C before export.")
    report(path)
