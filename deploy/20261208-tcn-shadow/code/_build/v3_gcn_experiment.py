"""Train a graph-TCN and a matched no-edge control on the frozen v3 splits."""
from __future__ import annotations

import argparse
from collections import Counter

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

import v3_pareto_decode as dec
import v3_recovery_veto as recovery
from v3_temporal_prepare import apply_channel_gain
import v3_temporal_train as vt
from common import load_config
from train import encode

OUT=vt.OUTPUT/"graph_tcn"
FOLDS=("f1","f2","f3")
KINDS=("no_edges","gcn")
CHANNELS=9
NODE_WIDTH=4


class ChannelGraphTCN(vt.TemporalNet):
    """Share node weights across electrodes and preserve each electrode's identity."""
    def __init__(self,kind,outputs):
        super().__init__("tcn",outputs)
        self.kind=kind
        self.stem=nn.Conv1d(18+CHANNELS*NODE_WIDTH,24,1)
        self.local=nn.Linear(2,NODE_WIDTH)
        self.message=nn.Linear(2,NODE_WIDTH,bias=False)
        if kind=="gcn":
            ij=torch.triu_indices(CHANNELS,CHANNELS,offset=1)
            self.register_buffer("edge_i",ij[0],persistent=False)
            self.register_buffer("edge_j",ij[1],persistent=False)
            self.register_buffer("diagonal",torch.eye(CHANNELS,dtype=torch.bool),persistent=False)
            self.edge_prior=nn.Parameter(torch.zeros(ij.shape[1]))

    @staticmethod
    def nodes(x):
        return x.reshape(x.shape[0],x.shape[1],2,CHANNELS).transpose(-1,-2)

    def edge_weights(self,nodes):
        # Each bin computes a graph only from the trajectory received so far.
        delta=nodes-torch.cat((nodes[:,:1],nodes[:,:-1]),dim=1)
        gram=(delta@delta.transpose(-1,-2)).cumsum(dim=1)
        norm=gram.diagonal(dim1=-2,dim2=-1).clamp_min(.05).sqrt()
        similarity=(gram/(norm.unsqueeze(-1)*norm.unsqueeze(-2))).clamp(-1,1)
        prior=nodes.new_zeros(CHANNELS,CHANNELS).index_put((self.edge_i,self.edge_j),self.edge_prior)
        prior=prior+prior.transpose(-1,-2)
        return (prior+1.5*similarity).masked_fill(self.diagonal,-torch.inf).softmax(dim=-1)

    def sequence(self,x):
        n=self.nodes(x)
        neighbors=self.edge_weights(n)@n if self.kind=="gcn" else n
        spatial=F.relu(self.local(n)+self.message(neighbors)).flatten(start_dim=2)
        h=self.stem(torch.cat((x,spatial),dim=-1).transpose(1,2))
        for layer in self.layers:
            left=(layer.kernel_size[0]-1)*layer.dilation[0]
            h=F.relu(layer(F.pad(h,(left,0))))
        return h.transpose(1,2)


def split_data(fold,cfg,report):
    sources=vt.read_json(vt.OUTPUT/"sources.json")
    splits=vt.read_json(vt.DATA/f"splits_{fold}.json")
    assert splits==report["splits"]
    roles={role:[n for n in sources["curated"] if splits[n]==role] for role in ("train","val","test")}
    pairs={}
    for role,names in roles.items():
        x,classes,counts=vt.assemble(sources["curated"],vt.OUTPUT/"features",names,cfg,cfg["train"]["seed"])
        assert counts=={n:{c:v for c,v in each.items() if v} for n,each in report["sessions"][role].items()}
        assert len(x)==report["window_counts"][role] and x.shape[1]==108
        pairs[role]=(x,encode(classes,cfg["classes"]))
    return roles,pairs,sources["negative"]


def probabilities(net,x,mu,scale):
    return torch.softmax(vt.network_logits(net,vt.tensor_features(x,mu,scale)),1).numpy()


def standalone(fold,kind,cfg,roles,negatives,net,mean,scale,training):
    names=roles["val"]+roles["test"]+negatives
    graph=vt.load_replays(names,lambda x:probabilities(net,x,mean,scale))
    baseline_path=vt.OUTPUT/"channel_augmentation"/fold
    baseline=vt.read_json(baseline_path/"tcn.json")
    base_pkg=torch.load(baseline_path/"tcn.pt",map_location="cpu",weights_only=True)
    base_net=vt.TemporalNet("tcn",len(cfg["classes"])).eval()
    base_net.load_state_dict(base_pkg["state"])
    reference=vt.load_replays(roles["val"],lambda x:probabilities(base_net,x,mean,scale))
    conf=cfg["decision"]["conf_min"]
    budget=vt.score_targets(reference,roles["val"],cfg,conf)["unmatched"]
    chosen=vt.val_operating_point(graph,roles["val"],cfg,budget)
    score=vt.score_targets(graph,roles["test"],cfg,conf)
    selected=vt.score_targets(graph,roles["test"],cfg,chosen) if chosen is not None else None
    if kind=="gcn":
        prior=net.edge_prior.detach().tolist()
        assert max(abs(v) for v in prior)>0
        training["learned_edge_prior_span"]=[min(prior),max(prior)]
    print(fold,kind,"fixed",score["hit"],score["unmatched"],"val_conf",chosen,flush=True)
    return dict(training=training,fixed_c=score,val_chosen_conf=chosen,val_budget=budget,selected=selected,
                d2_negatives=vt.score_negatives(graph,negatives,cfg,conf),reference=baseline["fixed_c"])


def train_variant(fold,kind):
    run=OUT/fold/kind
    run.mkdir(parents=True,exist_ok=True)
    cfg=load_config(vt.V3/"config.json")
    base=vt.OUTPUT/"channel_augmentation"/fold/"tcn.pt"
    reference=torch.load(base,map_location="cpu",weights_only=True)
    cfg["classes"]=reference["classes"]
    report=vt.read_json(vt.ROOT/"runs/v3_reset"/fold/"report.json")
    roles,pairs,negatives=split_data(fold,cfg,report)
    x,y=pairs["train"]
    mu=x.mean(0)
    scale=np.maximum(x.std(0),1e-5)
    np.testing.assert_allclose(mu,reference["mean"].numpy(),rtol=1e-6,atol=2e-5)
    np.testing.assert_allclose(scale,reference["scale"].numpy(),rtol=1e-6,atol=2e-5)
    cells={role:(vt.tensor_features(data,mu,scale),torch.from_numpy(names)) for role,(data,names) in pairs.items()}
    counts=np.bincount(y)
    weights=torch.tensor(np.minimum(counts.sum()/(len(counts)*counts),cfg["train"]["max_class_weight"]),
                         dtype=torch.float32)
    print(fold,kind,"verified same split and samples",len(x),flush=True)
    net,training=vt.train_model(kind,cfg,cells["train"],cells["val"],weights,cfg["train"]["seed"],
                                 run/"model.pt",mu,scale,training_log_features=x,
                                 channel_augmentation=True,network_factory=ChannelGraphTCN)
    result=standalone(fold,kind,cfg,roles,negatives,net,mu,scale,training)
    vt.write_json(run/"report.json",result)


def fuse_fold(fold):
    cfg=load_config(vt.V3/"config.json")
    splits=vt.read_json(vt.DATA/f"splits_{fold}.json")
    curated=vt.read_json(vt.OUTPUT/"sources.json")
    names=[name for name in curated["curated"] if splits[name]=="test"]
    negatives=curated["negative"]
    all_names=names+negatives
    prior=vt.read_json(recovery.OUT/f"{fold}.json")["results"]["consensus_recovery"]
    setup=prior["config"]
    entries,classes=dec.load_model(fold,all_names)
    cfg["classes"]=classes
    veto=torch.load(recovery.OUT/f"{fold}.pt",map_location="cpu",weights_only=True)
    recovery.add_probabilities(entries,veto)
    before=dec.route(entries,names,cfg,setup)
    assert (before["hit"],before["unmatched"])==(prior["score"]["hit"],prior["score"]["unmatched"])
    table={"frozen_consensus_recovery":dict(score=before,d2=dec.negative_cases(entries,negatives,cfg,setup))}
    for kind in KINDS:
        pkg=torch.load(OUT/fold/kind/"model.pt",map_location="cpu",weights_only=True)
        assert pkg["classes"]==classes
        net=ChannelGraphTCN(kind,len(classes)).eval()
        net.load_state_dict(pkg["state"])
        p=vt.load_replays(all_names,lambda x:probabilities(net,x,pkg["mean"].numpy(),pkg["scale"].numpy()))
        mixed={}
        for name in all_names:
            r=entries[name]
            members=list(r["models"][:3])+[p[name]["p"],r["pools"]["calibrated"]]
            mixed[name]=dec.raw_sources(r["t"],r["refs"],r["sec"],members,r["q"])
            mixed[name]["recovery"]=r["recovery"]
        outcome=dec.route(mixed,names,cfg,setup)
        table[kind]=dict(score=outcome,d2=dec.negative_cases(mixed,negatives,cfg,setup))
        print(fold,kind,"replaces channel member",outcome["hit"],outcome["unmatched"],flush=True)
    vt.write_json(OUT/fold/"fusion.json",table)


def sum_fused(rows):
    n,h,fp=(sum(x[field] for x in rows) for field in ("total","hit","unmatched"))
    assert n==480
    per_class={c:[sum(x["by_class"][c][i] for x in rows) for i in (0,1)] for c in vt.TARGETS}
    delays = [delay for row in rows for delay in row["delays"]]
    extra_types = Counter()
    for row in rows:
        extra_types.update(row["extra_types"])
    return dict(hit=h,total=n,unmatched=fp,recall=h/n,precision=h/(h+fp),f1=2*h/(n+h+fp),per_class=per_class,
                median_ms=1000*float(np.median(delays)),p90_ms=1000*float(np.percentile(delays,90)),
                extra_types=dict(extra_types))


def stress_test():
    """Replay a fixed one-electrode gain loss without changing the decoder."""
    attenuation = .35
    types = ("channel_tcn", *KINDS)
    scores = {kind: [] for kind in types}
    sources = vt.read_json(vt.OUTPUT / "sources.json")
    fold_index = {}
    for fold in FOLDS:
        splits = vt.read_json(vt.DATA / f"splits_{fold}.json")
        for name in sources["curated"]:
            if splits[name] == "test":
                assert name not in fold_index
                fold_index[name] = fold
    attenuation_channel = {name: i % CHANNELS for i, name in enumerate(sorted(fold_index))}
    for fold in FOLDS:
        cfg = load_config(vt.V3 / "config.json")
        names = [name for name, held_out in fold_index.items() if held_out == fold]
        paths = {"channel_tcn": vt.OUTPUT / "channel_augmentation" / fold / "tcn.pt"}
        paths.update({kind: OUT / fold / kind / "model.pt" for kind in KINDS})
        for kind, path in paths.items():
            pkg = torch.load(path, map_location="cpu", weights_only=True)
            cfg["classes"] = pkg["classes"]
            model = (vt.TemporalNet("tcn", len(cfg["classes"])) if kind == "channel_tcn"
                     else ChannelGraphTCN(kind, len(cfg["classes"])))
            model.load_state_dict(pkg["state"])
            model.eval()
            mean, scale = pkg["mean"].numpy(), pkg["scale"].numpy()
            replays = {}
            for name in names:
                gains = np.ones(CHANNELS)
                gains[attenuation_channel[name]] = attenuation
                replays.update(vt.load_replays(
                    [name], lambda x: probabilities(model, apply_channel_gain(x, gains), mean, scale)))
            scores[kind].append(vt.score_targets(replays, names, cfg, cfg["decision"]["conf_min"]))
    results = {kind: vt.pool_scores(rows) for kind, rows in scores.items()}
    vt.write_json(OUT / "weak_channel_stress.json",
                  dict(gain=attenuation, zero_indexed_channels=attenuation_channel, results=results))
    for kind, row in results.items():
        print(kind, "single weak channel", row["hit"], row["unmatched"], row["per_class"], flush=True)


def summarize():
    rows={}
    for kind in KINDS:
        files=[vt.read_json(OUT/f/kind/"report.json") for f in FOLDS]
        rows[kind]=dict(fixed_c=vt.pool_scores([r["fixed_c"] for r in files]),
                        validation_operating_point=vt.pool_scores([r["selected"] for r in files]),
                        parameters=files[0]["training"]["parameters"],
                        fold_counts=[(r["fixed_c"]["hit"],r["fixed_c"]["unmatched"],r["val_chosen_conf"]) for r in files])
    ref=[vt.read_json(OUT/f/"gcn"/"report.json")["reference"] for f in FOLDS]
    rows["channel_tcn"]={"fixed_c":vt.pool_scores(ref)}
    assert (rows["channel_tcn"]["fixed_c"]["hit"],rows["channel_tcn"]["fixed_c"]["unmatched"])==(436,77)
    fusion={}
    for kind in ("frozen_consensus_recovery",*KINDS):
        files=[vt.read_json(OUT/f/"fusion.json")[kind] for f in FOLDS]
        fusion[kind]=sum_fused([r["score"] for r in files])
        fusion[kind]["d2_per_fold"]=[{k:v["events"] for k,v in r["d2"].items()} for r in files]
        fusion[kind]["fold_counts"]=[(r["score"]["hit"],r["score"]["unmatched"]) for r in files]
    assert (fusion["frozen_consensus_recovery"]["hit"],fusion["frozen_consensus_recovery"]["unmatched"])==(442,24)
    vt.write_json(OUT/"summary.json",dict(single_model=rows,replacing_one_member=fusion))
    for k,v in rows.items():
        a=v["fixed_c"]
        print(k,"fixed C",a["hit"],a["unmatched"],a["per_class"],v.get("fold_counts"),flush=True)
    print("fused",fusion,flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    mode=p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--train",choices=FOLDS)
    mode.add_argument("--fuse",choices=FOLDS)
    mode.add_argument("--summary",action="store_true")
    mode.add_argument("--stress",action="store_true")
    p.add_argument("--kind",choices=KINDS)
    args=p.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    if args.train:
        if not args.kind:
            p.error("--train requires --kind")
        train_variant(args.train,args.kind)
    elif args.fuse:
        fuse_fold(args.fuse)
    elif args.stress:
        stress_test()
    else:
        summarize()


if __name__=="__main__":
    main()
