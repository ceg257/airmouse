"""Find validation-only causal decoding and model fusion for v3 event recall."""
from __future__ import annotations

import argparse
from collections import Counter
from itertools import product
from types import SimpleNamespace

import numpy as np
import torch

import v3_temporal_train as vt
from common import Model, load_config, softmax
from evaluate import match
from v3_onset_experiment import OnsetTCN, scores_onset

OUT = vt.OUTPUT / "recall_search"
FOLDS = ("f1", "f2", "f3")


def loading(fold, names, classes, include_highres, include_robust):
    root = vt.OUTPUT
    base = vt.ROOT / "runs/v3_reset" / fold
    np_model = Model.load(base/"model.npz")
    assert list(np_model.classes) == list(classes)
    grouped = {"mlp":vt.load_replays(names, lambda x: softmax(np_model.forward(x).astype(np.float64)))}
    paths = {"gain":root/"gain_augmentation"/fold/"tcn.pt",
             "plain":root/fold/"tcn.pt", "gru":root/fold/"gru.pt", "aux":root/"onset_aux"/fold/"model.pt"}
    if include_highres:
        paths["tcn50"] = root/"highres_50ms"/fold/"tcn50.pt"
    if include_robust:
        paths.update(channel=root/"channel_augmentation"/fold/"tcn.pt",
                     seed43=root/"gain_seed43"/fold/"tcn.pt",seed44=root/"gain_seed44"/fold/"tcn.pt")
    for key, path in paths.items():
        data = torch.load(path,map_location="cpu",weights_only=True)
        assert list(data["classes"]) == list(classes)
        mean,scale = data["mean"].numpy(),data["scale"].numpy()
        if key == "aux":
            net = OnsetTCN(len(classes)).eval()
            net.load_state_dict(data["state"])
            grouped[key] = vt.load_replays(names,lambda x:scores_onset(net,x,mean,scale)[0])
            continue
        net = vt.TemporalNet(data["kind"],len(classes)).eval()
        net.load_state_dict(data["state"])
        replay_path = root/"highres_50ms"/"replay" if key == "tcn50" else None
        grouped[key] = vt.load_replays(names,lambda x:torch.softmax(
            vt.network_logits(net,vt.tensor_features(x,mean,scale)),1).numpy(),replay_path)
        for name in names:
            assert np.array_equal(grouped["gain"][name]["t"],grouped[key][name]["t"])
            assert grouped["gain"][name]["refs"] == grouped[key][name]["refs"]
    compositions = [("gain",),("plain",),("aux",),("gru",),
                    ("gain","aux"),("gain","plain"),("gain","gru"),("gain","mlp"),
                    ("gain","plain","aux"),("gain","gru","aux"),("gain","plain","mlp")]
    if include_highres:
        compositions += [("tcn50",),("gain","tcn50"),("gain","aux","tcn50"),("gain","gru","tcn50")]
    if include_robust:
        compositions += [("channel",),("gain","channel"),("gain","seed43","seed44"),
                         ("gain","seed43","seed44","channel"),
                         ("gain","seed43","seed44","channel","tcn50"),
                         ("gain","seed43","seed44","aux"),
                         ("gain","seed43","seed44","gru","tcn50")]
    result = {}
    for members in compositions:
        result["+".join(members)] = {
            name:dict(grouped["gain"][name],p=np.mean([grouped[m][name]["p"] for m in members],axis=0))
            for name in names
        }
    return result


def rolling(p, steps):
    if steps == 1:
        return p
    cumul = np.concatenate((np.zeros_like(p[:1]),np.cumsum(p,axis=0,dtype=np.float64)))
    end = np.arange(1,len(p)+1)
    start = np.maximum(0,end-steps)
    return (cumul[end]-cumul[start])/(end-start)[:,None]


def prepare(replay, smoothing, conditioned=False):
    p = rolling(replay["p"],smoothing)
    activation = np.ones(len(p))
    if conditioned:
        target_prob = p[:,1:5]
        activation = target_prob.sum(1)
        best = target_prob.argmax(1)+1
        confidence = target_prob.max(1)/np.maximum(activation,1e-10)
    else:
        best,confidence=p.argmax(1),p.max(1)
    return SimpleNamespace(t=replay["t"],best=best,prob=confidence,activation=activation,
                           refs=replay["refs"],sec=replay["sec"])


def candidates(trace, enter, exit_ratio, classes, activity=0.0):
    good = (trace.prob >= enter*exit_ratio) & (trace.activation >= activity*exit_ratio)
    change = np.r_[True,trace.best[1:] != trace.best[:-1]]
    starts = np.flatnonzero(good & (change | ~np.r_[False,good[:-1]]))
    ends = np.flatnonzero(good & (np.r_[change[1:],True] | ~np.r_[good[1:],False])) + 1
    assert len(starts) == len(ends)
    strong = np.flatnonzero((trace.prob >= enter) & (trace.activation >= activity))
    where = np.searchsorted(strong,starts)
    valid = where < len(strong)
    selected = strong[where[valid]]
    ends = ends[valid]
    active = (selected < ends) & np.isin(trace.best[selected],np.flatnonzero(np.isin(classes,vt.TARGETS)))
    return selected[active], ends[active]


def confirm_events(trace,candidate_indices,run_ends,tap,hold,classes):
    i0 = candidate_indices
    index = trace.best[i0]
    is_tap = np.isin(index,[classes.index("index_click"),classes.index("middle_click")])
    pinch,ring = hold if isinstance(hold,(tuple,list)) else (hold,hold)
    hold_frames = np.where(index==classes.index("pinch"),pinch,ring)
    i1 = i0 + np.where(is_tap,tap,hold_frames)-1
    keep = i1<run_ends
    return i1[keep],run_ends[keep],index[keep]


def cooldown(trace,events,cross,same,classes,retry=False):
    confirmed,ended,idx = events
    past = -np.inf
    last = [-np.inf]*len(classes)
    output=[]
    for frame,end,i in zip(confirmed,ended,idx):
        t = float(trace.t[frame])
        deadline = max(past+cross,last[i]+same)
        if retry and t < deadline and deadline-t <= .4 and trace.t[end-1] >= deadline:
            next_frame = int(np.searchsorted(trace.t,deadline))
            if trace.t[next_frame]-t <= .4:
                frame = next_frame
                t = float(trace.t[frame])
        p = trace.prob[frame]
        if t-past >= cross and t-last[i] >= same:
            output.append(dict(t=round(float(t),3),cls=classes[i],prob=round(float(p),4)))
            past=t
            last[i]=t
    return output


def score(traces,events,cfg,details=False):
    total,hit,unmatched,seconds=0,0,0,0.
    classes=Counter()
    num=Counter()
    latency=[]
    detail={}
    early=0
    for trace, preds in zip(traces,events):
        m,f=match(trace.refs,preds,cfg)
        total += len(trace.refs)
        hit += len(m)
        unmatched += len(f)
        seconds += trace.sec
        if details:
            num.update(r["cls"] for r in trace.refs)
            classes.update(v["cls"] for v in m)
            latency.extend(v["latency_s"] for v in m)
            early += sum(v["latency_s"] <= .4 for v in m)
            for ev in f:
                same=[r for r in trace.refs if r["t0"]-cfg["eval"]["match_pre_s"]<=ev["t"]<=r["t1"]+cfg["eval"]["match_post_s"]]
                key="duplicate" if any(r["cls"]==ev["cls"] for r in same) else "wrong_near_action" if same else "outside"
                detail[key]=detail.get(key,0)+1
    values=dict(hit=hit,total=total,unmatched=unmatched,seconds=seconds,
                event_f1=2*hit/max(total+hit+unmatched,1),precision=hit/max(hit+unmatched,1))
    if details:
        values.update(delays=latency,by_class={c:[classes[c],num[c]] for c in num},
                      early_400=early,extra_types=detail)
    return values


def run(config,replays, names,cfg,details=True):
    mix,params = config
    smoothing,enter,exit_ratio,tap,hold,cross,same = params[:7]
    activity,retry = params[7:] if len(params)>7 else (0.0,False)
    traces=[prepare(replays[mix][name],smoothing,activity>0) for name in names]
    cl=cfg["classes"]
    events=[cooldown(t,confirm_events(t,*candidates(t,enter,exit_ratio,cl,activity),tap,hold,cl),
                     cross,same,cl,retry) for t in traces]
    return score(traces,events,cfg,details)


def choose_validation(replay, names, cfg, extended, ensemble_only=False):
    cl=cfg["classes"]
    assert cl == ["rest",*vt.TARGETS,"other"], cl
    best={}
    keys={
        "max_f1":lambda v:(v["event_f1"],v["hit"],-v["unmatched"]),
        "max_recall_with_precision_80":lambda v:(v["hit"],-v["unmatched"]) if v["precision"]>=.80 else (-1,0),
        "max_recall":lambda v:(v["hit"],-v["unmatched"]),
    }
    combinations=0
    for mix, sessions in replay.items():
        axes = product((1,3,5),(0.,.45,.65)) if extended else product((1,3,5),(0.,))
        for smoothing,activity in axes:
            traces = [prepare(sessions[name],smoothing,activity>0) for name in names]
            entrances=(.60,.72,.82,.90) if activity else (.50,.60,.68,.75,.80,.85,.90,.94)
            exits=(.55,) if activity else (.45,.65)
            if ensemble_only:
                confirms=((3,(5,6)),(4,(6,6)),(4,(6,8)),(4,(8,6)),(4,(8,8)),
                          (6,(8,8)),(6,(8,10)),(4,(10,6)),(6,(10,10)))
            else:
                confirms=((4,6),(4,8),(6,10)) if activity else tuple(product((4,6),(6,8,10)))
            for enter,exit_ratio in product(entrances,exits):
                runs=[candidates(t,enter,exit_ratio,cl,activity) for t in traces]
                for tap,hold in confirms:
                    converted=[confirm_events(t,*rr,tap,hold,cl) for t,rr in zip(traces,runs)]
                    rules=[(.32,.80,False),(.48,1.20,False),(.80,1.20,False),(1.20,1.20,False)]
                    if extended:
                        rules.extend(((.32,1.20,True),(.80,1.20,True)))
                    for cross,same,retry in rules:
                        events=[cooldown(t,r,cross,same,cl,retry) for t,r in zip(traces,converted)]
                        val=score(traces,events,cfg)
                        params=(mix,(smoothing,enter,exit_ratio,tap,hold,cross,same,activity,retry))
                        combinations+=1
                        for objective,key in keys.items():
                            value=key(val)
                            if objective not in best or value>best[objective][0]:
                                best[objective]=(value,params,val)
    return {k:dict(params=params,val=val) for k,(_,params,val) in best.items()},combinations


def result_path(include_highres,include_robust,ensemble_only):
    return OUT/("ensemble_tuned" if ensemble_only else "with_robust" if include_robust
                else "with_50ms" if include_highres else "existing")


def evaluate(fold, include_highres, include_robust, ensemble_only=False):
    sources=vt.read_json(vt.OUTPUT/"sources.json")
    split=vt.read_json(vt.DATA/f"splits_{fold}.json")
    roles={r:[n for n in sources["curated"] if split[n]==r] for r in ("train","val","test")}
    cfg=load_config(vt.V3/"config.json")
    cfg["classes"]=[c for c in cfg["classes"] if c!="clutch_three_open"]
    assert not (set(roles["test"]) & set(roles["train"]+roles["val"]))
    base=("gain",(1,.85,.45,6,10,1.20,1.20))
    # Model and decoder selection sees validation recordings only.
    validation=loading(fold,roles["val"],cfg["classes"],include_highres,include_robust)
    candidates_val = {k:v for k,v in validation.items() if k in {"gain+seed43+seed44","gain+seed43+seed44+channel"}} if ensemble_only else validation
    selected,n=choose_validation(candidates_val,roles["val"],cfg,include_highres,ensemble_only)
    print(fold,"validation selected",n,{k:(v["params"],v["val"]["hit"],v["val"]["unmatched"]) for k,v in selected.items()},flush=True)
    test=loading(fold,roles["test"]+sources["negative"],cfg["classes"],include_highres,include_robust)
    selected["gain_c"]={"params":base,"val":run(base,validation,roles["val"],cfg,False)}
    reference=vt.read_json(vt.OUTPUT/"gain_augmentation"/fold/"tcn.json")["fixed_c"]
    nc=run(base,test,roles["test"],cfg)
    assert (nc["hit"],nc["unmatched"])==(reference["hit"],reference["unmatched"])
    if include_highres:
        high=("tcn50",base[1])
        selected["tcn50_c"]={"params":high,"val":run(high,validation,roles["val"],cfg,False)}
    if include_robust:
        for tag,group in (("channel_c","channel"),("three_seed_c","gain+seed43+seed44"),
                          ("four_model_c","gain+seed43+seed44+channel")):
            params=(group,base[1])
            selected[tag]={"params":params,"val":run(params,validation,roles["val"],cfg,False)}
    for name,row in selected.items():
        row["test"]=run(row["params"],test,roles["test"],cfg)
        row["d2"]=run(row["params"],test,sources["negative"],cfg)
        scores=row["test"]
        print(fold,name,scores["hit"],scores["unmatched"],row["d2"]["unmatched"],flush=True)
    destination=result_path(include_highres,include_robust,ensemble_only)
    destination.mkdir(parents=True,exist_ok=True)
    vt.write_json(destination/f"{fold}.json",selected)


def summarize(include_highres,include_robust,ensemble_only=False):
    place=result_path(include_highres,include_robust,ensemble_only)
    folds=[vt.read_json(place/f"{f}.json") for f in FOLDS]
    output={}
    for key in folds[0]:
        scores=[f[key]["test"] for f in folds]
        deltas=[t for r in scores for t in r["delays"]]
        n=sum(s["total"] for s in scores)
        h=sum(s["hit"] for s in scores)
        fp=sum(s["unmatched"] for s in scores)
        totals={c:[sum(s["by_class"][c][j] for s in scores) for j in (0,1)] for c in vt.TARGETS}
        assert n==480
        output[key]=dict(hit=h,total=n,unmatched=fp,recall=h/n,precision=h/(h+fp),event_f1=2*h/(n+h+fp),
                         median_ms=1000*float(np.median(deltas)),p90_ms=1000*float(np.percentile(deltas,90)),
                         early_400=sum(s["early_400"] for s in scores),by_class=totals,
                         cases=[dict(parameters=r[key]["params"],val=[r[key]["val"]["hit"],r[key]["val"]["unmatched"]],
                                     test=[r[key]["test"]["hit"],r[key]["test"]["unmatched"]],
                                     d2_unmatched=r[key]["d2"]["unmatched"]) for r in folds])
        print(key,output[key],flush=True)
    vt.write_json(place/"summary.json",output)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    mode=p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--fold",choices=FOLDS)
    mode.add_argument("--summary",action="store_true")
    p.add_argument("--include-highres",action="store_true")
    p.add_argument("--include-robust",action="store_true")
    p.add_argument("--ensemble-only",action="store_true")
    args=p.parse_args()
    if args.ensemble_only:
        args.include_robust=True
    if args.include_robust:
        args.include_highres=True
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    if args.summary:
        summarize(args.include_highres,args.include_robust,args.ensemble_only)
    else:
        evaluate(args.fold,args.include_highres,args.include_robust,args.ensemble_only)


if __name__=="__main__":
    main()
