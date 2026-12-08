"""Train and replay an onset auxiliary head on the v3 TCN with gain augmentation."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

import v3_temporal_train as vt
from common import load_config
from evaluate import match
from guided import parse_trials, read_events
from infer_realtime import Pipeline
from train import encode

OUT = vt.OUTPUT / "onset_aux"
V3_RAW = vt.DATA.with_name("recordings_onset_v3")
DETECTION_CLASSES = ("no_start", *vt.TARGETS)
ONSET_START = 0.08
ONSET_END = 0.28
ONSET_WEIGHT = 0.25
GATE_MEMORY_S = 0.75
GATE_THRESHOLDS = (0.20, 0.30, 0.40, 0.50, 0.65, 0.80)


class OnsetTCN(vt.TemporalNet):
    def __init__(self, n_classes):
        super().__init__("tcn", n_classes)
        self.onset = nn.Linear(self.head.in_features, len(DETECTION_CLASSES))

    def forward(self, x):
        endpoint = self.sequence(x)[:, -1]
        return self.head(endpoint), self.onset(endpoint)


def trials_for(name, refs):
    source = V3_RAW / name
    raw_keys = defaultdict(list)
    for row in read_events(source):
        if row["event"] not in {"guide_key_onset", "guide_key_offset"}:
            continue
        cue = json.loads(row["label"])
        raw_keys[(cue["trial"], cue["attempt"], cue["action"], int(row["segment"]))].append(
            (row["event"], float(row["timeline_s"])))
    trials = [tr for tr in parse_trials(source) if not tr["invalid"]]
    used = set()
    for tr in trials:
        label = tr["action"]
        candidates = [(i, ref) for i, ref in enumerate(refs) if ref["cls"] == label
                      and tr["p1"] - .25 <= ref["t0"] < tr["p2"] and ref["t1"] <= tr["end"] + .05]
        if len(candidates) != 1 or candidates[0][0] in used:
            continue
        i, ref = candidates[0]
        used.add(i)
        start, end = ref["t0"], ref["t1"]
        if label in {"pinch", "clutch_thumb_ring"}:
            marks = raw_keys[(tr["trial"], tr["attempt"], label, tr["seg"])]
            if [event for event, _ in marks] != ["guide_key_onset", "guide_key_offset"]:
                continue
            if abs(marks[0][1] - start) > 0.002 or abs(marks[1][1] - end) > 0.002:
                continue
            source_kind = "verified_key_pair"
        else:
            # Reject whole-cue fallbacks and implausibly long bursts. AC boundaries are weak anchors.
            if end - start > 1.2 or (abs(start-tr["p1"]) < .06 and abs(end-tr["p2"]) < .06):
                continue
            source_kind = "ac_proxy"
        yield tr, ref, source_kind


def onset_examples(names):
    samples, targets = [], []
    weights = []
    count = Counter()
    for name in names:
        if not (V3_RAW / name / "events.csv").is_file():
            continue
        with np.load(vt.OUTPUT/"replay"/(name+".npz")) as item:
            t, x = item["t"], item["x"]
            refs = [dict(cls=c, t0=a, t1=b) for c, (a,b) in zip(item["labels"], item["bounds"])]
        for tr, ref, quality in trials_for(name, refs):
            cls, anchor, end = ref["cls"], ref["t0"], ref["t1"]
            pos = np.flatnonzero((t >= anchor + ONSET_START) & (t <= min(anchor + ONSET_END, end)))
            if not len(pos):
                continue
            count[f"{cls}/{quality}"] += 1
            ranges = [(DETECTION_CLASSES.index(cls), pos, 1.0 if quality == "verified_key_pair" else .6)]
            prep = np.flatnonzero((t >= tr["p0"] + .65) & (t <= min(tr["p1"]-.40,anchor-.30)))
            ranges.append((0, prep, 1.0))
            if quality == "verified_key_pair":
                hold = np.flatnonzero((t >= anchor + .50) & (t <= end-.20))
                after = np.flatnonzero((t >= end + .24) & (t <= min(end+.80,tr["end"]-.15)))
                ranges += [(0, hold, 1.), (0, after, .7)]
            for code, indices, weight in ranges:
                if len(indices) > 5:
                    indices = indices[np.linspace(0, len(indices)-1, 5, dtype=int)]
                for frame in indices:
                    samples.append(x[frame])
                    targets.append(code)
                    weights.append(weight)
    labels = np.array(targets, dtype=np.int64)
    assert set(labels) == {0, 1, 2, 3, 4}, count
    count["aux_samples"] = len(labels)
    return np.stack(samples), labels, np.asarray(weights, dtype=np.float32), count


def scores_onset(model, x, mean, scale):
    with torch.inference_mode():
        z = vt.tensor_features(x, mean, scale)
        main, onset = zip(*(model(batch) for batch in z.split(2048)))
        return torch.softmax(torch.cat(main), 1).numpy(), torch.softmax(torch.cat(onset), 1).numpy()


def train(fold, cfg, roles, sources, out):
    original_path = vt.OUTPUT/"gain_augmentation"/fold
    reference = torch.load(original_path/"tcn.pt", map_location="cpu", weights_only=True)
    archive = vt.read_json(vt.ROOT/"runs/v3_reset"/fold/"report.json")
    feats = vt.OUTPUT/"features"
    cfg["classes"] = reference["classes"]
    opts = cfg["train"]
    seed = opts["seed"]
    def dataset(role):
        x, names, stats = vt.assemble(sources["curated"], feats, roles[role], cfg, seed)
        assert stats == {n: {k:v for k,v in c.items() if v} for n,c in archive["sessions"][role].items()}
        return x, torch.from_numpy(encode(names, cfg["classes"]))
    train_x, train_y = dataset("train")
    val_x, val_y = dataset("val")
    mu, sd = reference["mean"], reference["scale"]
    np.testing.assert_allclose(train_x.mean(0), mu.numpy(), atol=2e-5, rtol=1e-6)
    np.testing.assert_allclose(train_x.std(0), sd.numpy(), atol=2e-5, rtol=1e-6)
    aux_raw, aux_y, quality, counts = onset_examples(roles["train"])
    aux_x, aux_y, quality = map(torch.from_numpy, (aux_raw,aux_y,quality))
    val_z = vt.tensor_features(val_x, mu.numpy(), sd.numpy())
    train_x = torch.from_numpy(train_x)
    cw = torch.bincount(train_y).float()
    cw = (cw.sum()/len(cw)/cw.clamp(min=1)).clamp(max=opts["max_class_weight"])
    phase_counts = torch.bincount(aux_y).float()
    quality = quality * (phase_counts.sum()/(len(phase_counts)*phase_counts[aux_y]))
    # Use the same gain trial initialization, shuffle and amplitude random stream for the main loss.
    torch.manual_seed(seed)
    net = OnsetTCN(len(cfg["classes"]))
    rand = np.random.default_rng(seed)
    main_gain = torch.Generator().manual_seed(seed+1207)
    aux_gain = torch.Generator().manual_seed(seed+1827)
    opt = torch.optim.AdamW(net.parameters(), lr=opts["lr"], weight_decay=opts["weight_decay"], foreach=False)
    best, best_ep, save = float("inf"), 0, None
    log = []
    print(fold, dict(counts), flush=True)
    for epoch in range(1,opts["epochs"]+1):
        net.train()
        order = rand.permutation(len(train_y))
        batch = opts["batch_size"]
        for i in range(0,len(order),batch):
            idx = order[i:i+batch]
            z = vt.gain_batch(train_x[idx],mu,sd,main_gain)
            main_loss = F.cross_entropy(net(z)[0],train_y[idx],weight=cw)
            # Give the smaller auxiliary dataset regular updates across the epoch.
            if (i//batch) % 4 == 0:
                ai = torch.randint(len(aux_y),(batch,),generator=aux_gain)
                az = vt.gain_batch(aux_x[ai],mu,sd,aux_gain)
                loss = F.cross_entropy(net(az)[1],aux_y[ai],reduction="none")
                main_loss = main_loss + ONSET_WEIGHT * (loss*quality[ai]).sum()/quality[ai].sum()
            opt.zero_grad(set_to_none=True)
            main_loss.backward()
            opt.step()
        net.eval()
        with torch.inference_mode():
            logits = torch.cat([net(chunk)[0] for chunk in val_z.split(2048)])
            val_loss = float(F.cross_entropy(logits,val_y,weight=cw))
        if not np.isfinite(val_loss):
            raise ValueError(f"Non-finite validation loss at epoch {epoch}")
        log.append(val_loss)
        if val_loss < best-1e-6:
            best, best_ep, save = val_loss,epoch,{k:v.detach().clone() for k,v in net.state_dict().items()}
        if epoch == 1 or epoch % 5 == 0:
            print(f"{fold} epoch {epoch} val={val_loss:.4f} best={best:.4f} at {best_ep}",flush=True)
        if epoch - best_ep >= opts["patience"]:
            break
    torch.save(dict(state=save,classes=cfg["classes"],onset_classes=list(DETECTION_CLASSES),mean=mu,scale=sd),
               out/"model.pt")
    net.load_state_dict(save)
    return dict(best_epoch=best_ep,history=log,anchor_counts=dict(counts))


class Gate(Pipeline):
    def __init__(self,cfg,threshold):
        super().__init__(SimpleNamespace(classes=cfg["classes"]),cfg)
        self.threshold = threshold
        self.last_start = {}
        self.vetoes = Counter()

    def push_scores(self,probability,onset,t):
        index = int(np.argmax(onset))
        if index and onset[index] >= self.threshold:
            self.last_start[DETECTION_CLASSES[index]] = t
        previous = self.last_fire_t
        event = self._decode(probability,t)
        if event and t-self.last_start.get(event["cls"],-np.inf) > GATE_MEMORY_S:
            self.last_fire_t = previous
            self.vetoes[event["cls"]] += 1
            return None
        if event:
            self.last_start.pop(event["cls"],None)
        return event


def replay_inputs(net, names, mean, scale):
    secondary = {}
    def score(x):
        p,q = scores_onset(net,x,mean,scale)
        secondary["latest"] = q
        return p
    result = {}
    for name in names:
        result.update(vt.load_replays([name],score))
        result[name]["q"] = secondary["latest"]
    return result


def early_score(replays, names, cfg):
    output = {c: [0,0,0,0] for c in vt.TARGETS}
    for n in names:
        session = replays[n]
        t,p = session["t"],session["p"]
        top = p.argmax(1)
        for ref in session["refs"]:
            c = ref["cls"]
            good = (top == cfg["classes"].index(c)) & (p.max(1) >= cfg["decision"]["conf_min"])
            bounds = t - ref["t0"]
            for i,cap in enumerate((.2,.3,.4)):
                output[c][i] += int(np.any(good & (bounds >= 0) & (bounds <= cap)))
            output[c][3] += 1
    return output


def pinch_clicks(replays,names,cfg):
    totals = Counter()
    before = cfg["eval"]["match_pre_s"]
    after = cfg["eval"]["match_post_s"]
    for name in names:
        trace = replays[name]
        events = vt.decode(trace,cfg,cfg["decision"]["conf_min"])
        hits,extras = match(trace["refs"],events,cfg)
        for r in trace["refs"]:
            if r["cls"] != "pinch":
                continue
            hit_time = next((h["t_event"] for h in hits if h["cls"]=="pinch" and h["t_label"]==r["t0"]),np.inf)
            wrong = [e for e in extras if e["cls"] in {"index_click","middle_click"}
                     and r["t0"]-before <= e["t"] <= r["t1"]+after]
            totals.update(trials_with_wrong_click=int(bool(wrong)),
                          wrong_clicks_before_pinch=sum(e["t"]<hit_time for e in wrong),
                          wrong_clicks_first_400ms=sum(e["t"]<=r["t0"]+.40 for e in wrong))
    return dict(totals)


def evaluate(fold,cfg,roles,out,meta,sources):
    case = torch.load(out/"model.pt",map_location="cpu",weights_only=True)
    old = torch.load(vt.OUTPUT/"gain_augmentation"/fold/"tcn.pt",map_location="cpu",weights_only=True)
    cfg["classes"] = case["classes"]
    mean,scale = case["mean"].numpy(),case["scale"].numpy()
    net = OnsetTCN(len(cfg["classes"])).eval()
    net.load_state_dict(case["state"])
    origin = vt.TemporalNet("tcn",len(cfg["classes"])).eval()
    origin.load_state_dict(old["state"])
    names = roles["val"] + roles["test"] + sources["negative"]
    replay = replay_inputs(net,names,mean,scale)
    base = vt.load_replays(names,lambda x: torch.softmax(vt.network_logits(origin,vt.tensor_features(x,mean,scale)),1).numpy())
    conf = cfg["decision"]["conf_min"]
    standard_decode = vt.decode

    def gated_decode(threshold):
        def decode(entry,cfg,conf):
            assert conf == cfg["decision"]["conf_min"]
            pipe = Gate(cfg,threshold)
            return [e for p,q,t in zip(entry["p"],entry["q"],entry["t"])
                    if (e:=pipe.push_scores(p,q,t)) is not None]
        return decode

    baseline = vt.score_targets(base,roles["test"],cfg,conf)
    fixed = vt.score_targets(replay,roles["test"],cfg,conf)
    click_breakdown = {"baseline":pinch_clicks(base,roles["test"],cfg),
                       "aux_unchanged_c":pinch_clicks(replay,roles["test"],cfg)}
    base_val = vt.score_targets(base,roles["val"],cfg,conf)
    try:
        choices = []
        for threshold in GATE_THRESHOLDS:
            vt.decode = gated_decode(threshold)
            val = vt.score_targets(replay,roles["val"],cfg,conf)
            choices.append((threshold,val))
        viable = [(g,v) for g,v in choices if v["unmatched"] <= base_val["unmatched"]]
        if viable:
            threshold,val = max(viable,key=lambda pair:(pair[1]["hit"],-pair[1]["unmatched"]))
            vt.decode = gated_decode(threshold)
            gated = vt.score_targets(replay,roles["test"],cfg,conf)
            click_breakdown["aux_with_gate"] = pinch_clicks(replay,roles["test"],cfg)
            gate_neg = vt.score_negatives(replay,sources["negative"],cfg,conf)
        else:
            threshold,val,gated,gate_neg = None,None,None,None
    finally:
        vt.decode = standard_decode
    record = dict(fold=fold,**meta,baseline=baseline,aux_unchanged_c=fixed,aux_with_gate=gated,
                  baseline_early=early_score(base,roles["test"],cfg),
                  aux_early=early_score(replay,roles["test"],cfg),
                  gate_threshold=threshold,gate_validation=val,baseline_validation=base_val,
                  pinch_click_breakdown=click_breakdown,
                  baseline_negatives=vt.score_negatives(base,sources["negative"],cfg,conf),
                  aux_negatives=vt.score_negatives(replay,sources["negative"],cfg,conf),
                  gated_negatives=gate_neg)
    vt.write_json(out/"report.json",record)
    print(fold,[(name, score and (score["hit"],score["unmatched"]))
                for name,score in (("gain",baseline),("aux",fixed),("gate",gated))],flush=True)


def summarize():
    records = [vt.read_json(OUT/fold/"report.json") for fold in ("f1","f2","f3")]
    pools = {key:vt.pool_scores([r[key] for r in records])
             for key in ("baseline","aux_unchanged_c","aux_with_gate")}
    assert (pools["baseline"]["hit"],pools["baseline"]["unmatched"]) == (434,85)
    curves = {key:{c:[sum(row[key][c][i] for row in records) for i in range(4)] for c in vt.TARGETS}
              for key in ("baseline_early","aux_early")}
    click_breakdown = {}
    for outcome in pools:
        tally = Counter()
        for row in records:
            tally.update(row.get("pinch_click_breakdown",{}).get(outcome,{}))
        click_breakdown[outcome] = dict(tally)
    validity = {row["fold"]:row["anchor_counts"] for row in records}
    vt.write_json(OUT/"summary.json",dict(pools=pools,curves_from_label_onset_ms=[200,300,400],
                                        curves=curves,training_anchors=validity,
                                        pinch_click_breakdown=click_breakdown,
                                        gate_thresholds={row["fold"]:row["gate_threshold"] for row in records},
                                        onset_positive_after_anchor_ms=[80,280],
                                        aux_weight=ONSET_WEIGHT,gate_memory_seconds=GATE_MEMORY_S))
    for name,r in pools.items():
        if r:
            print(name,r["hit"],r["unmatched"],r["median_ms"],r["p90_ms"],r["per_class"],r["extra_types"])
    print(curves)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--fold",choices=("f1","f2","f3"))
    mode.add_argument("--summary",action="store_true")
    parser.add_argument("--replay-only",action="store_true")
    args=parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    if args.summary:
        summarize()
        return
    out = OUT/args.fold
    out.mkdir(parents=True,exist_ok=True)
    cfg=load_config(vt.V3/"config.json")
    split=vt.read_json(vt.DATA/f"splits_{args.fold}.json")
    sources=vt.read_json(vt.OUTPUT/"sources.json")
    roles={role:[n for n in sources["curated"] if split[n]==role] for role in ("train","val","test")}
    assert not set(roles["test"]).intersection(roles["train"]+roles["val"])
    if args.replay_only:
        saved = vt.read_json(out/"report.json")
        meta = {k:saved[k] for k in ("best_epoch","history","anchor_counts")}
    else:
        meta = train(args.fold,cfg,roles,sources,out)
    evaluate(args.fold,cfg,roles,out,meta,sources)


if __name__ == "__main__":
    main()
