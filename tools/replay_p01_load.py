"""Offline P01 scheduling regression. No mouse output. Usage: python tools/replay_p01_load.py session.zip"""
import sys, json, zipfile
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'infer'))
from p01_tcn import P01
from f1_double_click_trial import TrialLive


def replay(path, stride):
    packets, costs = [], []
    ready = None
    with zipfile.ZipFile(path) as z:
        for name in z.namelist():
            if name.split('/')[-1] not in ('session.jsonl', 'game.jsonl'):
                continue
            with z.open(name) as stream:
                for line in stream:
                    r = json.loads(line)
                    if r['event'] == 'packet' and r['kind'] == 16:
                        packets.append(r)
                    elif r['event'] == 'inference' and r.get('scores'):
                        costs.append(r['compute_ms'])
                    elif r['event'] == 'ready' and ready is None:
                        ready = r['unix_ms']
    if not packets or not costs:
        raise ValueError('Need EMG and timed scored windows')
    torch.set_num_threads(1)
    model = P01(recall=True, stride=stride)
    actual = model._predict
    stages, proposals, resets = Counter(), Counter(), Counter()
    now = calls = 0
    ages = []

    def predict(ref):
        nonlocal calls, now
        # Replay measured full evaluation costs in order, cycling if necessary.
        now += max(0, costs[calls % len(costs)] - 2)
        calls += 1
        return actual(ref)

    def log(event, **fields):
        if event == 'pipeline_reset':
            resets[fields['cause']] += 1
        if event == 'gesture' and (ready is None or packet['unix_ms'] >= ready):
            proposals[fields['label']] += 1

    model._predict = predict
    live = TrialLive(model, None, lambda *args: True, .25, (True, True, True), lambda: now, log)
    for packet in packets:
        received = packet['host_ms']
        now = max(now, received)
        frame = SimpleNamespace(ts_ms=packet['device_ms'], count=packet['count'],
                                data=np.asarray(packet['samples'], dtype=np.int16).T)
        # Budget 2 ms per packet for bookkeeping including feature-only steps.
        now += 2
        live.push(frame, received_ms=received)
        stages[model.stage] += 1
        if model.stage == 'scored':
            ages.append(now-received)
    print(dict(stride=stride, packets=len(packets), stages=dict(stages),
               resets=dict(resets), scored_ms=np.percentile(ages, [50,95,100]).tolist() if ages else [],
               candidates_after_ready=dict(proposals)))


if __name__ == '__main__':
    replay(sys.argv[1], int(sys.argv[2]) if len(sys.argv)>2 else 2)
