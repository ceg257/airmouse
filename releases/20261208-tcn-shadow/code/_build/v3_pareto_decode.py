"""Evaluate soft onset vetoes, short-lived recovery protection and robust fusion."""
from __future__ import annotations

import argparse
import csv
from itertools import product

import numpy as np
import torch

import v3_temporal_train as vt
from common import load_config
from v3_onset_experiment import OnsetTCN,scores_onset
from v3_rest_calibration import OUT as CALIBRATION
from v3_temporal_prepare import apply_channel_gain
from v3_tune_recall import candidates,confirm_events,prepare,score

OUT=vt.OUTPUT/"pareto"
FOLDS=("f1","f2","f3")
BASE=dict(pool="mean",smooth=1,enter=.85,tap=6,hold=10,cross=1.2,same=1.2,veto=False,guard=0.,
          rescue=False,rescue_strength=.48)
SOFT=dict(BASE,veto=True,guard=2.0)


def load_model(fold,names):
    root=vt.OUTPUT
    paths=[root/variant/fold/"tcn.pt" for variant in
           ("gain_augmentation","gain_seed43","gain_seed44","channel_augmentation")]
    data_bank=[]
    onset_ref=torch.load(root/"onset_aux"/fold/"model.pt",weights_only=True,map_location="cpu")
    classes=onset_ref["classes"]
    onset=OnsetTCN(len(classes)).eval()
    onset.load_state_dict(onset_ref["state"])
    for path in paths + [CALIBRATION/fold/"tcn.pt"]:
        pkg=torch.load(path,weights_only=True,map_location="cpu")
        assert pkg["classes"]==classes
        net=vt.TemporalNet("tcn",len(classes)).eval()
        net.load_state_dict(pkg["state"])
        data_bank.append((net,pkg["mean"].numpy(),pkg["scale"].numpy()))
    gen=vt.read_json(CALIBRATION/fold/"calibration.json")["by_session"]
    result={}
    for name in names:
        with np.load(root/"replay"/(name+".npz")) as data:
            x,t=data["x"],data["t"]
            refs=[dict(cls=str(c),t0=float(a),t1=float(b)) for c,(a,b) in zip(data["labels"],data["bounds"])]
            sec=float(data["seconds"])
        models=[]
        for i,(net,mu,sd) in enumerate(data_bank):
            v=x if i!=len(data_bank)-1 else apply_channel_gain(x,np.asarray(gen[name]))
            models.append(torch.softmax(vt.network_logits(net,vt.tensor_features(v,mu,sd)),1).numpy())
        q=scores_onset(onset,x,onset_ref["mean"].numpy(),onset_ref["scale"].numpy())[1]
        result[name]=raw_sources(t,refs,sec,models,q)
    return result,classes


def raw_sources(t,refs,sec,models,q):
    p=np.stack(models)
    four=p[:4]
    trimmed=np.sort(four,axis=0)[1:3].mean(axis=0)
    geometric=np.exp(np.log(np.maximum(four,1e-6)).mean(axis=0))
    geo=geometric/geometric.sum(axis=1,keepdims=True)
    mean=four.mean(axis=0)
    return dict(pools=dict(mean=mean,trimmed=trimmed/trimmed.sum(axis=1,keepdims=True),
                           light=.875*mean+.125*p[-1],
                           geom35=.65*mean+.35*geo,geom70=.3*mean+.7*geo,
                           geometric=geo,five=p.mean(axis=0),calibrated=p[-1]),
                models=four,q=q,t=t,sec=sec,refs=refs)


def frames(entry,config,cl):
    trace=prepare(dict(p=entry["pools"][config["pool"]],t=entry["t"],refs=entry["refs"],sec=entry["sec"]),
                  config["smooth"])
    runs=candidates(trace,config["enter"],.45,cl)
    primary=confirm_events(trace,*runs,config["tap"],config["hold"],cl)
    fallback=confirm_events(trace,*candidates(trace,.68,.45,cl),max(config["tap"],5),max(config["hold"],8),cl)
    return trace,(primary,fallback)


def decisions(trace,steps,entry,config,classes):
    main,rescue=steps
    candidates_at=[(i,label,False) for i,_,label in zip(*main)]
    if config["rescue"]:
        candidates_at.extend((i,label,True) for i,_,label in zip(*rescue))
        candidates_at.sort(key=lambda row:(row[0],row[2]))
    last_at=-np.inf
    last_class=-1
    same=[-np.inf]*len(classes)
    out=[]
    for i,label,from_rescue in candidates_at:
        t=trace.t[i]
        if t-last_at < config["cross"] or t-same[label] < config["same"]:
            continue
        release = config.get("release",0.)
        if config["veto"] or config["guard"] or from_rescue or release:
            begin=np.searchsorted(trace.t,t-.62)
            onset=entry["q"][begin:i+1,1:].max(axis=0)
            own=onset[label-1]
            opposite=np.max(np.delete(onset,label-1))
            votes=int(np.count_nonzero(entry["models"][:,i].argmax(1)==label))
            if from_rescue and (votes<3 or own<config["rescue_strength"] or opposite>own+.12):
                continue
            if config["veto"] and opposite>=.68 and opposite-own>=.24 and votes<4:
                continue
            after_tap_for_hold = (config.get("release_after_tap_for_hold", False)
                                  and last_class in (1,2) and label in (3,4))
            if (release and (last_class in (3,4) or after_tap_for_hold)
                    and t-last_at<3.2 and entry["recovery"][i]>=release
                    and (own<.72 or opposite>own+.12)):
                continue
            # Only challenge a candidate in the recovery period; explicit new onset
            # or a settled quiet period can permit another gesture.
            window=config["guard"] if last_class in (3,4) else min(config["guard"],.9)
            if config["guard"] and t-last_at<window:
                between=max(int(np.searchsorted(trace.t,last_at+.16)),begin)
                quiet=entry["pools"]["mean"][between:i,0] >= .85
                sustained_quiet=np.any(np.convolve(quiet.astype(int),np.ones(3,dtype=int),"valid")==3) if len(quiet)>=3 else False
                if not sustained_quiet and own<.56 and (votes<4 or trace.prob[i]<.94):
                    continue
        out.append(dict(t=round(float(t),3),cls=classes[label],prob=float(trace.prob[i])))
        last_at=t
        last_class=label
        same[label]=t
    return out


def route(entries,names,cfg,config,details=True):
    traces=[]
    events=[]
    for name in names:
        entry=entries[name]
        t,steps=frames(entry,config,cfg["classes"])
        traces.append(t)
        events.append(decisions(t,steps,entry,config,cfg["classes"]))
    return score(traces,events,cfg,details)


def negative_cases(entries,names,cfg,config,frame_builder=frames):
    output={}
    for name in names:
        with (vt.D2/name/"events.csv").open(encoding="utf-8-sig",newline="") as h:
            rows=list(csv.DictReader(h))
        import json
        mode=json.loads(next(r["label"] for r in rows if r["event"].endswith("session_start")))["capture_mode"]
        phases={}
        for row in rows:
            if row["event"].endswith("cue_requested"):
                j=json.loads(row["label"])
                if j.get("action")=="other_finger_adjust":
                    phases.setdefault((j["trial"],j.get("attempt",1)),{})[j["phase"]]=float(row["timeline_s"])
        exclude=[(p[1],p.get(2,p[1]+3)) for p in phases.values() if 1 in p]
        source=entries[name]
        trace,steps=frame_builder(source,config,cfg["classes"])
        events=decisions(trace,steps,source,config,cfg["classes"])
        output[mode]=dict(events=sum(not any(a<=e["t"]<=b for a,b in exclude) for e in events),
                          seconds=source["sec"]-sum(b-a for a,b in exclude))
    return output


def choose(entries,names,cfg):
    all_trials=[]
    for pool,smooth,enter,conf,cross in product(("mean","trimmed","geometric","five","calibrated","light"),(1,3),
                                                (.78,.85,.91),((6,10),(5,8),(4,6)),(.48,1.2)):
        config=dict(BASE,pool=pool,smooth=smooth,enter=enter,tap=conf[0],hold=conf[1],cross=cross)
        ready=[frames(entries[n],config,cfg["classes"]) for n in names]
        traces=[t for t,_ in ready]
        for veto,guard,rescue in product((False,True),(0.,1.8,2.4),(False,True)):
            option=dict(config,veto=veto,guard=guard,rescue=rescue)
            predicted=[decisions(t,times,entries[n],option,cfg["classes"]) for (t,times),n in zip(ready,names)]
            scores=score(traces,predicted,cfg,False)
            all_trials.append((option,scores))
    baseline=route(entries,names,cfg,BASE,False)
    # Use the original validation false-event budget first, then consider an additional
    # two events across both validation recordings as an explicitly separate operating point.
    output={}
    geometric=[]
    for w,pool in ((0.,"mean"),(.35,"geom35"),(.7,"geom70"),(1.,"geometric")):
        for enter in (.76,.80,.85,.90,.93):
            config=dict(BASE,pool=pool,enter=enter)
            val=route(entries,names,cfg,config,False)
            if val["hit"]>=baseline["hit"] and val["unmatched"]<=baseline["unmatched"]:
                geometric.append((config,val,w))
    best_config,best_val,_=max(geometric,key=lambda row:(row[1]["hit"],-row[1]["unmatched"],
                                                        -row[2],-abs(row[0]["enter"]-.85)))
    output["consensus_guarded"]=dict(config=best_config,val=best_val)
    for o in (0,2):
        allowed=[(c,s) for c,s in all_trials if s["unmatched"]<=baseline["unmatched"]+o]
        chosen=max(allowed,key=lambda pair:(pair[1]["hit"],-pair[1]["unmatched"]))
        output[f"budget_plus_{o}"]=dict(config=chosen[0],val=chosen[1])
    f1=max(all_trials,key=lambda pair:(pair[1]["event_f1"],pair[1]["hit"],-pair[1]["unmatched"]))
    output["max_f1"]=dict(config=f1[0],val=f1[1])
    for key,config in (("four_c",BASE),("fixed_soft",SOFT),("fixed_rescue",dict(BASE,rescue=True)),
                       ("calibrated_c",dict(BASE,pool="calibrated")),
                       ("five_c",dict(BASE,pool="five")),("light_c",dict(BASE,pool="light")),
                       ("five_rescue",dict(BASE,pool="five",rescue=True,rescue_strength=.65)),
                       ("light_rescue",dict(BASE,pool="light",rescue=True,rescue_strength=.65)),
                       ("five_soft",dict(SOFT,pool="five"))):
        output[key]=dict(config=config,val=route(entries,names,cfg,config,False))
    return output


def evaluate(fold):
    sources=vt.read_json(vt.OUTPUT/"sources.json")
    split=vt.read_json(vt.DATA/f"splits_{fold}.json")
    roles={r:[n for n in sources["curated"] if split[n]==r] for r in ("val","test")}
    cfg=load_config(vt.V3/"config.json")
    validation,classes=load_model(fold,roles["val"])
    cfg["classes"]=classes
    assert classes==["rest",*vt.TARGETS,"other"]
    selected=choose(validation,roles["val"],cfg)
    test,check=load_model(fold,roles["test"]+sources["negative"])
    assert check==classes
    for name,row in selected.items():
        row["test"]=route(test,roles["test"],cfg,row["config"])
        row["d2"]=negative_cases(test,sources["negative"],cfg,row["config"])
        print(fold,name,row["val"]["hit"],row["val"]["unmatched"],row["test"]["hit"],row["test"]["unmatched"],
              {k:v["events"] for k,v in row["d2"].items()},flush=True)
    ref=vt.read_json(vt.OUTPUT/"recall_search"/"with_robust"/f"{fold}.json")["four_model_c"]["test"]
    now=selected["four_c"]["test"]
    assert (now["hit"],now["unmatched"])==(ref["hit"],ref["unmatched"])
    OUT.mkdir(parents=True,exist_ok=True)
    vt.write_json(OUT/f"{fold}.json",selected)


def summarize():
    folds=[vt.read_json(OUT/f"{f}.json") for f in FOLDS]
    result={}
    for k in folds[0]:
        r=[f[k]["test"] for f in folds]
        nt,h,fp=[sum(x[key] for x in r) for key in ("total","hit","unmatched")]
        lat=[v for x in r for v in x["delays"]]
        counts={c:[sum(x["by_class"][c][j] for x in r) for j in (0,1)] for c in vt.TARGETS}
        assert nt==480 and sum(v[0] for v in counts.values())==h
        result[k]=dict(hit=h,total=nt,unmatched=fp,recall=h/nt,precision=h/(h+fp),
                       f1=2*h/(nt+h+fp),median_ms=1000*float(np.median(lat)),p90_ms=1000*float(np.percentile(lat,90)),
                       by_class=counts,
                       folds=[dict(config=f[k]["config"],hit=f[k]["test"]["hit"],unmatched=f[k]["test"]["unmatched"],
                                   d2=f[k]["d2"]) for f in folds])
        print(k,h,fp,counts,result[k]["median_ms"],result[k]["p90_ms"],flush=True)
    assert (result["four_c"]["hit"],result["four_c"]["unmatched"])==(439,38)
    vt.write_json(OUT/"summary.json",result)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    mode=parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--fold",choices=FOLDS)
    mode.add_argument("--summary",action="store_true")
    args=parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    if args.summary:
        summarize()
    else:
        evaluate(args.fold)


if __name__=="__main__":
    main()
