"""Fit a TCN with clipped channel calibration from the first complete EMG window."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
from itertools import islice
from pathlib import Path

import numpy as np
import torch

from v3_temporal_prepare import apply_channel_gain
import v3_temporal_train as vt
from common import EMG_COLS, features_from_cfg, load_config, notch_iir
from dataset import discover, gap_s
from train import encode

OUT = vt.OUTPUT / "rest_calibration"


def prefix_levels(session, cfg):
    n = cfg["window"]["window_samples"]
    with (session / "emg.csv").open(encoding="utf-8-sig", newline="") as handle:
        rows = list(islice(csv.DictReader(handle),n))
    timeline = np.asarray([float(row["timeline_s"]) for row in rows])
    if (len(rows)!=n or len({row["segment"] for row in rows})!=1
            or np.any(np.diff(timeline)<=0) or np.any(np.diff(timeline)>gap_s(cfg))):
        return None
    x = np.asarray([[float(r[ch]) for ch in EMG_COLS] for r in rows],dtype=np.float32)
    dev = cfg["device"]
    filtered,_ = notch_iir(x,dev["emg_hz"],float(dev["notch_hz"]),float(dev["notch_q"]))
    rms = features_from_cfg(filtered,cfg).reshape(-1,18)[:,:9]
    quiet = np.argsort(np.median(rms,axis=1))[:4]
    return np.median(rms[quiet],axis=0).tolist()


def prepare():
    cfg=load_config(vt.V3/"config.json")
    OUT.mkdir(parents=True,exist_ok=True)
    src=vt.read_json(vt.OUTPUT/"sources.json")
    curated={p.name:p for p in discover(vt.DATA)}
    paths=[curated[n] for n in src["curated"]] + [vt.D2/n for n in src["negative"]]
    with ThreadPoolExecutor(max_workers=6) as pool:
        levels=dict(zip((p.name for p in paths),pool.map(lambda p:prefix_levels(p,cfg),paths)))
    vt.write_json(OUT/"prefix_levels.json",levels)
    print("Calibration baselines",len(levels),"invalid prefix",sum(v is None for v in levels.values()),flush=True)


def train(fold):
    out=OUT/fold
    out.mkdir(parents=True,exist_ok=True)
    core=vt.OUTPUT/"gain_augmentation"/fold
    ckpt=torch.load(core/"tcn.pt",map_location="cpu",weights_only=True)
    cfg=load_config(vt.V3/"config.json")
    cfg["classes"]=ckpt["classes"]
    splits=vt.read_json(vt.DATA/f"splits_{fold}.json")
    sources=vt.read_json(vt.OUTPUT/"sources.json")
    original=vt.read_json(vt.ROOT/"runs/v3_reset"/fold/"report.json")
    levels=vt.read_json(OUT/"prefix_levels.json")
    roles={role:[n for n in sources["curated"] if splits[n]==role] for role in ("train","val","test")}
    assert set(roles["train"]).isdisjoint(roles["val"]+roles["test"])
    anchor = np.median([levels[n] for n in roles["train"] if "20261206" in n and levels[n] is not None],axis=0)
    gains={n:np.ones(9,dtype=np.float32) if level is None else np.clip(np.exp(.5*(anchor-level)),.5,2.).astype(np.float32)
           for n,level in levels.items()}
    seed=cfg["train"]["seed"]
    pairs={}
    for role,names in roles.items():
        x,classes,stats=vt.assemble(sources["curated"],vt.OUTPUT/"features",names,cfg,seed,gains)
        assert stats=={k:{c:v for c,v in row.items() if v} for k,row in original["sessions"][role].items()}
        pairs[role]=x,encode(classes,cfg["classes"])
    mean=pairs["train"][0].mean(0)
    scale=np.maximum(pairs["train"][0].std(0),1e-5)
    counts=np.bincount(pairs["train"][1])
    weights=torch.tensor(np.minimum(counts.sum()/len(counts)/np.maximum(counts,1),cfg["train"]["max_class_weight"]),
                         dtype=torch.float32)
    tensors={role:(vt.tensor_features(x,mean,scale),torch.from_numpy(y)) for role,(x,y) in pairs.items()}
    net,details=vt.train_model("tcn",cfg,tensors["train"],tensors["val"],weights,seed,out/"tcn.pt",mean,scale,
                               training_log_features=pairs["train"][0])
    vt.write_json(out/"calibration.json",dict(anchor_train_median=anchor.tolist(),alpha=.5,gain_limits=[.5,2.],
                                             by_session={k:v.tolist() for k,v in gains.items()}))
    names=roles["val"]+roles["test"]+sources["negative"]
    def probabilities(name,x):
        adjusted=apply_channel_gain(x,gains[name])
        return torch.softmax(vt.network_logits(net,vt.tensor_features(adjusted,mean,scale)),1).numpy()
    entries={}
    for name in names:
        entries.update(vt.load_replays([name],lambda x:probabilities(name,x)))
    floor=cfg["decision"]["conf_min"]
    fixed=vt.score_targets(entries,roles["test"],cfg,floor)
    vt.write_json(out/"report.json",dict(**details,fixed_c=fixed,
                                      d2_negatives=vt.score_negatives(entries,sources["negative"],cfg,floor)))
    print(fold,fixed["hit"],fixed["unmatched"],fixed["per_class"],flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    mode=p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--prepare",action="store_true")
    mode.add_argument("--fold",choices=("f1","f2","f3"))
    args=p.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    if args.prepare:
        prepare()
    else:
        train(args.fold)


if __name__ == "__main__":
    main()
