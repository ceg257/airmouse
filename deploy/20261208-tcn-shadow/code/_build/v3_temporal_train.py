"""Compare compact RNN, GRU and TCN with the v3 MLP on identical EMG windows."""
from __future__ import annotations

import argparse
from collections import Counter
from copy import deepcopy
import csv
import hashlib
import json
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from v3_temporal_prepare import DATA, D2, OUTPUT, ROOT, TARGETS, V3, assemble
from common import Model, load_config, softmax
from evaluate import match
from infer_realtime import Pipeline
from train import encode, metrics

KINDS = ("rnn", "gru", "tcn")
HIGHRES = "tcn50"
GAIN_AUG = dict(min_gain=0.5, max_gain=2.0, probability=0.75)
CHANNEL_AUG = dict(min_gain=0.75, max_gain=4/3, gain_probability=0.7, dropout_probability=0.1)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


class TemporalNet(nn.Module):
    def __init__(self, kind, outputs):
        super().__init__()
        self.kind = kind
        if kind in ("tcn", HIGHRES):
            width = 24
            self.stem = nn.Conv1d(18, width, 1)
            dilations = (1, 2, 4) if kind == HIGHRES else (1, 2)
            self.layers = nn.ModuleList(nn.Conv1d(width, width, 3, dilation=d) for d in dilations)
        elif kind == "rnn":
            width = 54
            self.recurrent = nn.RNN(18, width, batch_first=True)
        else:
            width = 27
            self.recurrent = nn.GRU(18, width, batch_first=True)
        self.head = nn.Linear(width, outputs)

    def sequence(self, x):
        if self.kind in ("tcn", HIGHRES):
            h = self.stem(x.transpose(1, 2))
            for layer in self.layers:
                left = (layer.kernel_size[0] - 1) * layer.dilation[0]
                h = F.relu(layer(F.pad(h, (left, 0))))
            return h.transpose(1, 2)
        return self.recurrent(x)[0]

    def forward(self, x):
        return self.head(self.sequence(x)[:, -1, :])


def validate_network(net):
    generator = torch.Generator().manual_seed(307)
    steps = 12 if net.kind == HIGHRES else 6
    x = torch.randn((4, steps, 18), generator=generator)
    changed = x.clone()
    changed[:, 3:] += 10
    with torch.inference_mode():
        torch.testing.assert_close(net.sequence(x)[:, :3], net.sequence(changed)[:, :3], atol=0, rtol=0)
        assert net(x).shape == (4, net.head.out_features)


def tensor_features(x, mean, scale):
    return torch.from_numpy(((x - mean) / scale).astype(np.float32).reshape(len(x), -1, 18))


def gain_batch(x, mean, scale, rng):
    batch_size = len(x)
    factor = torch.exp(torch.empty(batch_size, 1).uniform_(
        math.log(GAIN_AUG["min_gain"]), math.log(GAIN_AUG["max_gain"]), generator=rng))
    enabled = torch.rand(batch_size, 1, generator=rng) < GAIN_AUG["probability"]
    # RMS and mean absolute difference are both homogeneous under positive scale.
    changed = torch.log1p(factor * torch.expm1(x))
    x = torch.where(enabled, changed, x)
    return ((x - mean) / scale).reshape(batch_size, -1, 18)


def vary_channels(z, mean, scale, rng):
    n, steps, _ = z.shape
    opts = CHANNEL_AUG
    factors = torch.exp(torch.empty(n,1,9).uniform_(math.log(opts["min_gain"]),math.log(opts["max_gain"]),
                                                   generator=rng))
    factors = torch.where(torch.rand(n,1,1,generator=rng)<opts["gain_probability"],factors,1.0)
    factor = torch.cat((factors,factors),2)
    mu,sd = mean.reshape(1,steps,18),scale.reshape(1,steps,18)
    out = (torch.log1p(factor*torch.expm1((z*sd+mu).clamp_min(0)))-mu)/sd
    drop = torch.rand(n,generator=rng) < opts["dropout_probability"]
    channel = torch.randint(9,(n,),generator=rng)
    row = torch.arange(n)[drop]
    out[row,:,channel[drop]] = 0.
    out[row,:,channel[drop]+9] = 0.
    return out


@torch.inference_mode()
def network_logits(net, x):
    return torch.cat([net(chunk) for chunk in x.split(2048)])


def train_model(kind, cfg, train, validation, class_weights, seed, model_path, mean, scale,
                training_log_features=None, channel_augmentation=False, network_factory=TemporalNet):
    torch.manual_seed(seed)
    net = network_factory(kind, len(class_weights))
    validate_network(net)
    opts = cfg["train"]
    optimizer = torch.optim.AdamW(net.parameters(), lr=opts["lr"], weight_decay=opts["weight_decay"],
                                  betas=(0.9, 0.999), eps=1e-8, foreach=False)
    x, y = train
    val_x, val_y = validation
    val_weights = class_weights[val_y]
    rng = np.random.default_rng(seed)
    if training_log_features is not None:
        augmented_rng = torch.Generator().manual_seed(seed + 1207)
        raw = torch.from_numpy(training_log_features)
        mean_tensor, scale_tensor = torch.from_numpy(mean), torch.from_numpy(scale)
    channel_rng = torch.Generator().manual_seed(seed+2043)
    best, best_epoch, best_state = float("inf"), 0, None
    history = []
    for ep in range(1, opts["epochs"] + 1):
        net.train()
        order = rng.permutation(len(x))
        batch = opts["batch_size"]
        for start in range(0, len(order), batch):
            indices = order[start:start + batch]
            labels = y[indices]
            optimizer.zero_grad(set_to_none=True)
            if training_log_features is None:
                xs = x[indices]
            else:
                xs = gain_batch(raw[indices], mean_tensor, scale_tensor, augmented_rng)
                if channel_augmentation:
                    xs = vary_channels(xs,mean_tensor,scale_tensor,channel_rng)
            loss = F.cross_entropy(net(xs), labels, weight=class_weights)
            loss.backward()
            optimizer.step()
        net.eval()
        logits = network_logits(net, val_x)
        loss = float((F.cross_entropy(logits, val_y, reduction="none") * val_weights).sum() / val_weights.sum())
        if not np.isfinite(loss):
            raise RuntimeError(f"{kind} validation loss is not finite")
        history.append(loss)
        if loss < best - 1e-6:
            best, best_epoch = loss, ep
            best_state = {key: value.detach().clone() for key, value in net.state_dict().items()}
        if ep == 1 or ep % 5 == 0:
            print(f"{model_path.parent.name}/{kind} epoch {ep} val={loss:.4f} best={best:.4f} (epoch {best_epoch})",
                  flush=True)
        if ep - best_epoch >= opts["patience"]:
            break
    net.load_state_dict(best_state)
    torch.save(dict(kind=kind, state=best_state, mean=torch.from_numpy(mean), scale=torch.from_numpy(scale),
                    classes=list(cfg["classes"]),
                    gain_augmentation=GAIN_AUG if training_log_features is not None else None,
                    channel_augmentation=CHANNEL_AUG if channel_augmentation else None), model_path)
    stored = torch.load(model_path, map_location="cpu", weights_only=True)
    restored = network_factory(stored["kind"], len(stored["classes"])).eval()
    restored.load_state_dict(stored["state"])
    torch.testing.assert_close(network_logits(restored, val_x[:16]), network_logits(net, val_x[:16]), atol=0, rtol=0)
    return restored, dict(history=history, best_epoch=best_epoch,
                          parameters=sum(p.numel() for p in restored.parameters()))


def load_replays(names, probabilities, replay_dir=None):
    replays = {}
    replay_dir = OUTPUT / "replay" if replay_dir is None else replay_dir
    for name in names:
        with np.load(replay_dir / (name + ".npz")) as data:
            refs = [dict(cls=cls, t0=float(a), t1=float(b))
                    for cls, (a, b) in zip(data["labels"], data["bounds"])]
            replays[name] = dict(p=probabilities(data["x"]), t=data["t"], refs=refs, sec=float(data["seconds"]))
    return replays


def decode(entry, cfg, conf):
    if conf == cfg["decision"]["conf_min"]:
        use = cfg
    else:
        use = deepcopy(cfg)
        use["decision"]["conf_min"] = conf
    pipeline = Pipeline(SimpleNamespace(classes=cfg["classes"]), use)
    events = []
    for p, t in zip(entry["p"], entry["t"]):
        ev = pipeline._decode(p, t)
        if ev is not None:
            events.append(ev)
    return events


def score_targets(replays, names, cfg, conf):
    h, n, fp, secs = 0, 0, 0, 0.0
    correct, totals, extras = Counter(), Counter(), Counter()
    delays = []
    sessions = {}
    before, after = cfg["eval"]["match_pre_s"], cfg["eval"]["match_post_s"]
    for name in names:
        entry = replays[name]
        refs = entry["refs"]
        events = decode(entry, cfg, conf)
        hits, unpaired = match(refs, events, cfg)
        assert len(hits) + len(unpaired) == len(events)
        h += len(hits)
        n += len(refs)
        fp += len(unpaired)
        secs += entry["sec"]
        correct.update(v["cls"] for v in hits)
        totals.update(r["cls"] for r in refs)
        delays.extend(v["latency_s"] for v in hits)
        for e in unpaired:
            nearby = [r for r in refs if r["t0"] - before <= e["t"] <= r["t1"] + after]
            if any(r["cls"] == e["cls"] for r in nearby):
                extras["repeat_of_target"] += 1
            elif nearby:
                extras["wrong_class_near_target"] += 1
            else:
                extras["outside_reference"] += 1
        sessions[name] = dict(hit=len(hits), total=len(refs), unmatched=len(unpaired), seconds=entry["sec"],
                              per_class=dict(Counter(v["cls"] for v in hits)))
    return dict(hit=h, total=n, unmatched=fp, seconds=secs, extra_types=dict(extras),
                per_class={c: [correct[c], totals[c]] for c in TARGETS}, delays=delays,
                by_session=sessions)


def score_negatives(replays, names, cfg, conf):
    outcomes = {}
    for name in names:
        entry = replays[name]
        events = decode(entry, cfg, conf)
        with (D2 / name / "events.csv").open(encoding="utf-8-sig", newline="") as handle:
            rows = list(csv.DictReader(handle))
        mode = json.loads(next(r["label"] for r in rows if r["event"].endswith("session_start")))["capture_mode"]
        phases = {}
        for row in rows:
            if row["event"].endswith("cue_requested"):
                j = json.loads(row["label"])
                if j.get("action") == "other_finger_adjust":
                    phases.setdefault((j["trial"], j.get("attempt", 1)), {})[j["phase"]] = float(row["timeline_s"])
        excluded = [(ph[1], ph.get(2, ph[1]+3)) for ph in phases.values() if 1 in ph]
        valid = [v for v in events if not any(a <= v["t"] <= b for a, b in excluded)]
        outcomes[mode] = dict(events=len(valid), seconds=entry["sec"] - sum(b-a for a, b in excluded))
    return outcomes


def val_operating_point(sources, names, cfg, budget):
    grid = (0.55, 0.65, 0.75, 0.80, 0.85, 0.90, 0.95, 0.98, 0.995, 1.0)
    candidates = [(conf, score_targets(sources, names, cfg, conf)) for conf in grid]
    viable = [(conf, scores) for conf, scores in candidates if scores["unmatched"] <= budget]
    if not viable:
        return None
    return max(viable, key=lambda v: (v[1]["hit"], -v[1]["unmatched"], -abs(v[0]-0.85)))[0]


def pool_scores(items):
    if any(item is None for item in items):
        return None
    hit = sum(item["hit"] for item in items)
    total = sum(item["total"] for item in items)
    unmatched = sum(item["unmatched"] for item in items)
    seconds = sum(item["seconds"] for item in items)
    delays = [t for item in items for t in item["delays"]]
    per_class = {c: [sum(item["per_class"][c][i] for item in items) for i in (0, 1)] for c in TARGETS}
    extras = Counter()
    for item in items:
        extras.update(item["extra_types"])
    return dict(hit=hit, total=total, recall=hit/total, unmatched=unmatched,
                unmatched_per_hour=unmatched*3600/seconds, seconds=seconds,
                event_f1=2*hit/(total+hit+unmatched), per_class=per_class, extra_types=dict(extras),
                median_ms=1000*float(np.median(delays)) if delays else None,
                p90_ms=1000*float(np.percentile(delays, 90)) if delays else None)


def summarize():
    results = {}
    for kind in ("mlp", *KINDS):
        folds = [read_json(OUTPUT / fold / f"{kind}.json") for fold in ("f1", "f2", "f3")]
        fixed = [row["fixed_c"] for row in folds]
        assert all(row["total"] == 160 for row in fixed)
        sets = [set(row["by_session"]) for row in fixed]
        assert len(set.union(*sets)) == sum(map(len, sets)) == 24
        assert len({row["parameters"] for row in folds}) == 1
        results[kind] = dict(parameters=folds[0]["parameters"], fixed_c=pool_scores(fixed),
                             val_matched_budget=pool_scores([row["test_at_val_budget"] for row in folds]),
                             folds=[dict(fold=row["fold"], hit=row["fixed_c"]["hit"],
                                         unmatched=row["fixed_c"]["unmatched"], conf=row["val_chosen_conf"],
                                         epoch=row.get("best_epoch"), d2=row["d2_negatives"])
                                    for row in folds])
    assert (results["mlp"]["fixed_c"]["hit"], results["mlp"]["fixed_c"]["unmatched"]) == (423, 121)
    assert len({row["fixed_c"]["seconds"] for row in results.values()}) == 1
    summary = dict(input_shape=[6, 18], sample_hz=500, history_ms=600, seed=42,
                   precondition="Frozen v3 data and event references. Original C for primary scores.", results=results)
    write_json(OUTPUT / "summary.json", summary)
    for kind, result in results.items():
        score = result["fixed_c"]
        print(kind, f'{score["hit"]}/{score["total"]}', f'unmatched={score["unmatched"]}',
              f'Median/P90={score["median_ms"]:.0f}/{score["p90_ms"]:.0f} ms', score["per_class"],
              f'F1={score["event_f1"]:.3f}')


def summarize_gain():
    cfg = load_config(V3 / "config.json")
    path = OUTPUT / "gain_augmentation"
    before = {"0.5": [], "1.0": [], "2.0": []}
    after = {factor: [] for factor in before}
    tuned_before, tuned_after = [], []
    for fold in ("f1", "f2", "f3"):
        reference = read_json(OUTPUT / fold / "tcn.json")
        experiment = read_json(path / fold / "tcn.json")
        assert experiment["gain_augmentation"] == GAIN_AUG
        pkg = torch.load(OUTPUT / fold / "tcn.pt", map_location="cpu", weights_only=True)
        cfg["classes"] = pkg["classes"]
        net = TemporalNet("tcn", len(cfg["classes"])).eval()
        net.load_state_dict(pkg["state"])
        names = list(reference["fixed_c"]["by_session"])
        mean, scale = pkg["mean"].numpy(), pkg["scale"].numpy()
        before["1.0"].append(reference["fixed_c"])
        after["1.0"].append(experiment["fixed_c"])
        tuned_before.append(reference["test_at_val_budget"])
        tuned_after.append(experiment["test_at_val_budget"])
        for g in (0.5, 2.0):
            def scaled_probs(x):
                z = np.log1p(g*np.expm1(x))
                return torch.softmax(network_logits(net, tensor_features(z, mean, scale)), 1).numpy()

            replay = load_replays(names, scaled_probs)
            before[str(g)].append(score_targets(replay, names, cfg, cfg["decision"]["conf_min"]))
            after[str(g)].append(experiment["amplitude_stress_fixed_c"][str(g)])
    comparison = {factor: {"original": pool_scores(before[factor]), "augmented": pool_scores(after[factor])}
                  for factor in before}
    assert all(v["original"]["total"] == v["augmented"]["total"] == 480 for v in comparison.values())
    result = dict(training_augmentation=GAIN_AUG, folds=3, seed=42, fixed_c=comparison,
                  clean_val_budget=dict(original=pool_scores(tuned_before), augmented=pool_scores(tuned_after)))
    write_json(path / "comparison.json", result)
    for factor, cases in comparison.items():
        print(factor, {key: (v["hit"], v["unmatched"], v["per_class"]) for key, v in cases.items()}, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--fold", choices=("f1", "f2", "f3"))
    mode.add_argument("--summary", action="store_true")
    mode.add_argument("--gain-summary", action="store_true")
    parser.add_argument("--models", nargs="+", choices=(*KINDS, HIGHRES), default=KINDS)
    parser.add_argument("--baseline-only", action="store_true")
    parser.add_argument("--gain-augmentation", action="store_true",
                        help="Train only the TCN with window-wide amplitude augmentation")
    parser.add_argument("--channel-augmentation", action="store_true")
    parser.add_argument("--model-seed", type=int)
    parser.add_argument("--threads", type=int, default=1)
    args = parser.parse_args()
    if args.summary:
        summarize()
        return
    if args.gain_summary:
        torch.set_num_threads(args.threads)
        summarize_gain()
        return
    highres = args.models == [HIGHRES]
    if HIGHRES in args.models and not highres:
        parser.error("--models tcn50 must run alone")
    if args.gain_augmentation and args.models not in (["tcn"], [HIGHRES]):
        parser.error("--gain-augmentation requires --models tcn or --models tcn50")
    if args.channel_augmentation and (not args.gain_augmentation or args.models != ["tcn"]):
        parser.error("--channel-augmentation requires --models tcn --gain-augmentation")
    if args.model_seed is not None and (not args.gain_augmentation or args.models != ["tcn"]
                                        or args.channel_augmentation):
        parser.error("--model-seed requires --models tcn --gain-augmentation")
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    fold = args.fold
    data_cache = OUTPUT / "highres_50ms" if highres else OUTPUT
    if args.model_seed is not None:
        out = OUTPUT / f"gain_seed{args.model_seed}" / fold
    elif args.channel_augmentation:
        out = OUTPUT / "channel_augmentation" / fold
    elif highres:
        out = data_cache / fold
    else:
        out = (OUTPUT / "gain_augmentation" if args.gain_augmentation else OUTPUT) / fold
    out.mkdir(parents=True, exist_ok=True)
    old = ROOT / "runs/v3_reset" / fold
    old_model = Model.load(old / "model.npz")
    old_report = read_json(old / "report.json")
    cfg = load_config(V3 / "config.json")
    assert cfg == old_report["config"], "v3 training config differs from the frozen configuration"
    if highres:
        cfg["features"]["bins"] = 12
    cfg["classes"] = list(old_model.classes)
    seed = cfg["train"]["seed"]
    model_seed = seed if args.model_seed is None else args.model_seed
    sources = read_json(data_cache / "sources.json")
    splits = read_json(DATA / f"splits_{fold}.json")
    assert splits == old_report["splits"]
    roles = {role: [s for s in sources["curated"] if splits[s] == role] for role in ("train", "val", "test")}
    pairs = {}
    for role, names in roles.items():
        x, y_names, per_session = assemble(sources["curated"], data_cache / "features", names, cfg, seed)
        assert x.shape[1] == cfg["features"]["bins"] * 18
        assert len(x) == old_report["window_counts"][role]
        # Ignore class keys with zero windows in the original report.
        assert per_session == {name: {k:v for k,v in counts.items() if v}
                               for name,counts in old_report["sessions"][role].items()}, role
        pairs[role] = (x, encode(y_names, cfg["classes"]))

    mean = pairs["train"][0].mean(0)
    scale = np.maximum(pairs["train"][0].std(0), 1e-5)
    if not highres:
        np.testing.assert_allclose(mean, old_model.mean, rtol=1e-6, atol=2e-5)
        np.testing.assert_allclose(scale, old_model.scale, rtol=1e-6, atol=2e-5)
    names = roles["val"] + roles["test"] + sources["negative"]
    train_counts = np.bincount(pairs["train"][1], minlength=len(cfg["classes"]))
    weights = train_counts.sum() / (len(train_counts) * np.maximum(train_counts, 1))
    weights = np.minimum(weights, float(cfg["train"]["max_class_weight"]))
    weights = torch.tensor(weights, dtype=torch.float32)
    tensors = {role: (tensor_features(x, mean, scale), torch.from_numpy(y)) for role, (x,y) in pairs.items()}
    print(f"{fold} verified frozen samples {[(role,len(t[0])) for role,t in tensors.items()]}", flush=True)
    base = load_replays(names, lambda x: softmax(old_model.forward(x).astype(np.float64)))
    fixed = cfg["decision"]["conf_min"]
    budget = score_targets(base, roles["val"], cfg, fixed)["unmatched"]

    def report_model(kind, replay, details):
        fixed_result = score_targets(replay, roles["test"], cfg, fixed)
        chosen = val_operating_point(replay, roles["val"], cfg, budget)
        on_budget = score_targets(replay, roles["test"], cfg, chosen) if chosen is not None else None
        result = dict(fold=fold, seed=seed if kind=="mlp" else model_seed, architecture=kind, **details,
                      fixed_c=fixed_result, d2_negatives=score_negatives(replay, sources["negative"], cfg, fixed),
                      val_unmatched_budget=budget, val_chosen_conf=chosen, test_at_val_budget=on_budget,
                      input_manifest=hashlib.sha256((V3/"manifest.json").read_bytes()).hexdigest())
        write_json(out / f"{kind}.json", result)
        print(f'{fold}/{kind} {fixed_result["hit"]}/{fixed_result["total"]} unmatched={fixed_result["unmatched"]} '
              f'val_conf={chosen}', flush=True)

    def stress_test(probabilities):
        results = {}
        for factor in (0.5, 2.0):
            scaled = load_replays(roles["test"], lambda x: probabilities(np.log1p(factor*np.expm1(x))),
                                  data_cache / "replay")
            results[str(factor)] = score_targets(scaled, roles["test"], cfg, fixed)
        return results

    report_model("mlp", base, dict(parameters=sum(w.size+b.size for w,b in zip(old_model.W,old_model.b))))
    baseline = read_json(ROOT / "runs/v3_reset/eval_summary.json")
    expected = next(v for v in baseline if v["tag"] == "v3_reset" and v["fold"] == fold)
    actual = read_json(out / "mlp.json")["fixed_c"]
    assert (actual["hit"], actual["total"], actual["unmatched"]) == (expected["hit"], expected["total"], expected["fp"])
    if args.baseline_only:
        return
    for kind in args.models:
        path = out / f"{kind}.pt"
        if path.exists() and (out / f"{kind}.json").exists():
            continue
        gain_input = pairs["train"][0] if args.gain_augmentation else None
        net, details = train_model(kind, cfg, tensors["train"], tensors["val"], weights, model_seed, path, mean, scale,
                                   training_log_features=gain_input,channel_augmentation=args.channel_augmentation)
        x, y = tensors["test"]
        details["window_test"] = metrics(y.numpy(), network_logits(net, x).argmax(1).numpy(), cfg["classes"])

        def probabilities(z):
            return torch.softmax(network_logits(net, tensor_features(z, mean, scale)), 1).numpy()

        replay = load_replays(names, probabilities, data_cache / "replay")
        if args.gain_augmentation:
            details["gain_augmentation"] = GAIN_AUG
            details["amplitude_stress_fixed_c"] = stress_test(probabilities)
        if args.channel_augmentation:
            details["channel_augmentation"] = CHANNEL_AUG
        report_model(kind, replay, details)


if __name__ == "__main__":
    main()
