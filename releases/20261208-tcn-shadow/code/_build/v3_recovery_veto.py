"""Train a causal hold-recovery veto and replay its event-level effect on v3."""
from __future__ import annotations

import argparse
from collections import Counter

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

import v3_pareto_decode as dec
import v3_temporal_train as vt
from common import load_config
from v3_onset_experiment import V3_RAW, trials_for

OUT=dec.OUT/"recovery"
FOLDS=("f1","f2","f3")
HORIZONS=(0.,.36,.72,1.08,1.44,1.92)


def causal_history(x,t):
    tail=x[:,-18:]
    indices=[np.searchsorted(t,t-lag+1e-9,side="right")-1 for lag in HORIZONS]
    beginning=indices[-1]
    good=beginning>=0
    gaps=np.r_[0,np.cumsum(np.diff(t)>.12)]
    good &= gaps==gaps[np.maximum(beginning,0)]
    for lag,idx in zip(HORIZONS,indices):
        good &= t-lag-t[np.maximum(idx,0)]<=.12
    features=np.column_stack([tail[np.maximum(i,0)] for i in indices])
    return features,good


def read_trial_data(name):
    with np.load(vt.OUTPUT/"replay"/(name+".npz")) as saved:
        t=saved["t"]
        features,good=causal_history(saved["x"],t)
        refs=[dict(cls=str(c),t0=float(a),t1=float(b)) for c,(a,b) in zip(saved["labels"],saved["bounds"])]
    return t,features,good,refs


def labeled_examples(names):
    features=[]
    label=[]
    counts=Counter()
    for name in names:
        if not (V3_RAW/name/"events.csv").is_file():
            continue
        t,x,good,refs=read_trial_data(name)
        for tr,ref,quality in trials_for(name,refs):
            start,end=ref["t0"],ref["t1"]
            spans=[(0,"quiet_prep",tr["p0"]+.65,min(tr["p1"]-.4,start-.25)),
                   (0,"target_start",start+.12,min(end,start+.72))]
            if quality=="verified_key_pair":
                spans.extend(((0,"hold",start+.5,end-.18),
                              (1,ref["cls"]+"/post_hold",end+.22,min(end+1.35,tr["end"]-.15))))
            for cls,tag,lo,hi in spans:
                positions=np.flatnonzero(good & (t>=lo) & (t<=hi))
                if len(positions)>7:
                    positions=positions[np.linspace(0,len(positions)-1,7,dtype=int)]
                if len(positions):
                    features.extend(x[positions])
                    label.extend([float(cls)]*len(positions))
                    counts[tag]+=len(positions)
    return np.asarray(features,dtype=np.float32),np.asarray(label,dtype=np.float32),dict(counts)


def architecture():
    return nn.Sequential(nn.Linear(18*len(HORIZONS),24),nn.ReLU(),nn.Linear(24,1))


def train(roles,path):
    x,y,counts=labeled_examples(roles["train"])
    xv,yv,val_counts=labeled_examples(roles["val"])
    mu=np.mean(x,axis=0)
    scale=np.maximum(np.std(x,axis=0),1e-4)
    tx,ty=torch.from_numpy((x-mu)/scale),torch.from_numpy(y)
    vx,vy=torch.from_numpy((xv-mu)/scale),torch.from_numpy(yv)
    assert 0<sum(y)<len(y) and 0<sum(yv)<len(yv)
    pos=torch.tensor(float((len(y)-y.sum())/y.sum()))
    torch.manual_seed(604)
    net=architecture()
    optim=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.002)
    generator=torch.Generator().manual_seed(605)
    best=float("inf")
    history=[]
    best_state=None
    for epoch in range(24):
        net.train()
        for batch in torch.randperm(len(tx),generator=generator).split(128):
            loss=F.binary_cross_entropy_with_logits(net(tx[batch]).ravel(),ty[batch],pos_weight=pos)
            optim.zero_grad(set_to_none=True)
            loss.backward()
            optim.step()
        net.eval()
        with torch.inference_mode():
            val=float(F.binary_cross_entropy_with_logits(net(vx).ravel(),vy,pos_weight=pos))
        history.append(val)
        if val<best-1e-6:
            best=val
            best_epoch=epoch+1
            best_state={k:v.detach().clone() for k,v in net.state_dict().items()}
        if epoch+1-best_epoch>=5:
            break
    torch.save(dict(state=best_state,mean=torch.from_numpy(mu),scale=torch.from_numpy(scale)),path)
    return dict(train_counts=counts,val_counts=val_counts,history=history,best_epoch=best_epoch)


def add_probabilities(entries,pkg):
    net=architecture().eval()
    net.load_state_dict(pkg["state"])
    for name,entry in entries.items():
        t,x,good,_=read_trial_data(name)
        np.testing.assert_array_equal(t,entry["t"])
        z=(torch.from_numpy(x)-pkg["mean"])/pkg["scale"]
        with torch.inference_mode():
            p=net(z).ravel().sigmoid().numpy()
        p[~good]=0.
        entry["recovery"]=p


def choose_config(entries,names,cfg,baseline):
    cands=[]
    for config in baseline.values():
        for threshold in (0.,.65,.8,.9):
            trial=dict(config,release=threshold)
            m=dec.route(entries,names,cfg,trial,False)
            cands.append((trial,m))
    reference=dec.route(entries,names,cfg,baseline["consensus"],False)
    good=[c for c in cands if c[1]["unmatched"]<=reference["unmatched"]]
    return max(good,key=lambda c:(c[1]["hit"],-c[1]["unmatched"],-bool(c[0]["release"])))


def evaluate(fold):
    OUT.mkdir(parents=True,exist_ok=True)
    names=vt.read_json(vt.OUTPUT/"sources.json")
    split=vt.read_json(vt.DATA/f"splits_{fold}.json")
    roles={r:[n for n in names["curated"] if split[n]==r] for r in ("train","val","test")}
    assert set(roles["train"]).isdisjoint(roles["val"]+roles["test"])
    cfg=load_config(vt.V3/"config.json")
    path=OUT/f"{fold}.pt"
    run=train(roles,path)
    pkg=torch.load(path,map_location="cpu",weights_only=True)
    old=vt.read_json(dec.OUT/f"{fold}.json")
    bases=dict(consensus=old["consensus_guarded"]["config"],five_soft=old["five_soft"]["config"],
               five_rescue=old["five_rescue"]["config"],
               combined=dict(old["five_soft"]["config"],rescue=True,rescue_strength=.65))
    validation,classes=dec.load_model(fold,roles["val"])
    cfg["classes"]=classes
    add_probabilities(validation,pkg)
    selected,val=choose_config(validation,roles["val"],cfg,bases)
    test,check=dec.load_model(fold,roles["test"]+names["negative"])
    assert classes==check
    add_probabilities(test,pkg)
    choices=dict(combined=bases["combined"],consensus_recovery=dict(bases["consensus"],release=.8),
                 combined_recovery=dict(bases["combined"],release=.8),validation_selected=selected)
    results={}
    for key,setup in choices.items():
        score=dec.route(test,roles["test"],cfg,setup)
        d2=dec.negative_cases(test,names["negative"],cfg,setup)
        results[key]=dict(config=setup,score=score,d2=d2)
        print(fold,key,score["hit"],score["unmatched"],flush=True)
    vt.write_json(OUT/f"{fold}.json",dict(training=run,validation=val,results=results))


def summarize():
    folds=[vt.read_json(OUT/f"{f}.json") for f in FOLDS]
    summary={}
    for key in folds[0]["results"]:
        rows=[r["results"][key] for r in folds]
        scores=[r["score"] for r in rows]
        h,n,fp=(sum(s[k] for s in scores) for k in ("hit","total","unmatched"))
        assert n==480
        classes={c:[sum(s["by_class"][c][i] for s in scores) for i in (0,1)] for c in vt.TARGETS}
        assert sum(r[0] for r in classes.values())==h
        delays=[d for s in scores for d in s["delays"]]
        summary[key]=dict(hit=h,total=n,unmatched=fp,recall=h/n,precision=h/(h+fp),by_class=classes,
                          median_ms=float(np.median(delays)*1000),p90_ms=float(np.percentile(delays,90)*1000),
                          folds=[dict(config=r["config"],hit=r["score"]["hit"],unmatched=r["score"]["unmatched"],
                                      d2=r["d2"]) for r in rows])
        print(key,summary[key],flush=True)
    vt.write_json(OUT/"summary.json",summary)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    mode=p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--fold",choices=FOLDS)
    mode.add_argument("--summary",action="store_true")
    args=p.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    if args.summary:
        summarize()
    else:
        evaluate(args.fold)


if __name__=="__main__":
    main()
