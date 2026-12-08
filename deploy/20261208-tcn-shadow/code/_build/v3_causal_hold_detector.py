"""Compare a dedicated long-gesture detector with and without causal rest calibration."""
from __future__ import annotations

import argparse
from collections import Counter
from functools import partial
from types import SimpleNamespace

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

import v3_hold_specialist as hold
import v3_pareto_decode as dec
import v3_phase_sequence as phase
import v3_recovery_veto as recovery
import v3_temporal_train as vt
from common import load_config
from evaluate import match
from guided import parse_trials
from v3_gcn_experiment import sum_fused
from v3_onset_experiment import V3_RAW
from v3_temporal_prepare import apply_channel_gain

OUT = vt.OUTPUT / "causal_hold_detector"
TARGETS = ("hold", "tap", "return", "quiet")
CALIBRATION_SECONDS = 1.2
DECREASES = (0., .08, .12, .16)


def prefix_baseline(t, wave, first_contiguous):
    """Read only the initial quiet wave endpoints available before the deadline."""
    deadline = float(t[0] + CALIBRATION_SECONDS)
    take = first_contiguous[t[first_contiguous] < deadline]
    if len(take) < 25 or t[take[-1]] < deadline - .12:
        return deadline, np.zeros(9), np.zeros(9, dtype=bool)
    rms = np.sqrt(np.mean(wave[take] ** 2, axis=1))
    median = np.median(rms, axis=0)
    quiet = np.percentile(rms, 90, axis=0) <= 2.5 * median
    usable = quiet & np.isfinite(median) & (median > .5)
    if usable.sum() < 6:
        usable[:] = False
    return deadline, median, usable


def test_prefix_invariance(row):
    deadline, med, good = row["calibration"]
    changed = row["raw"].copy()
    changed[row["t"] >= deadline] *= 17
    when, levels, mask = prefix_baseline(row["t"], changed, row["groups"][0])
    assert deadline == when
    np.testing.assert_array_equal(med, levels)
    np.testing.assert_array_equal(good, mask)


def read_inputs(fold, roles, negatives, classes):
    names = roles["train"] + roles["val"] + roles["test"] + negatives
    streams = phase.read_streams(fold, names, classes)
    for name, row in streams.items():
        with np.load(phase.FINE / "replay" / f"{name}.npz") as replay:
            np.testing.assert_array_equal(row["t"], replay["t"])
            row["fixed"] = replay["x"].astype(np.float32)
            refs = [dict(cls=str(c), t0=float(a), t1=float(b))
                    for c, (a, b) in zip(replay["labels"], replay["bounds"])]
        row["refs"] = refs
        if name in negatives:
            # These continuous background recordings have no explicit quiet startup prompt.
            row["calibration"] = (float(row["t"][0]), np.zeros(9), np.zeros(9, dtype=bool))
        else:
            row["calibration"] = prefix_baseline(row["t"], row["raw"], row["groups"][0])
            test_prefix_invariance(row)
            first_execution = min(trial["p1"] for trial in parse_trials(V3_RAW / name))
            # This is a protocol audit only. It never chooses calibration samples.
            row["execution_margin"] = first_execution - row["calibration"][0]
            assert row["execution_margin"] >= 0., (name, row["execution_margin"])
    anchors = np.asarray([np.where(row["calibration"][2], row["calibration"][1], np.nan)
                          for row in (streams[n] for n in roles["train"])])
    anchor = np.nanmedian(anchors, axis=0)
    assert np.all(np.isfinite(anchor)) and min(anchor) > 0
    for row in streams.values():
        deadline, levels, usable = row["calibration"]
        gain = np.ones(9, dtype=np.float32)
        gain[usable] = np.clip(np.sqrt(anchor[usable] / levels[usable]), .5, 2.)
        ready = row["t"] >= deadline
        row["calibrated"] = row["fixed"].copy()
        row["calibrated"][ready] = apply_channel_gain(row["fixed"][ready], gain)
        row["gain"] = gain.tolist()
        np.testing.assert_array_equal(row["fixed"][~ready], row["calibrated"][~ready])
    return streams, anchor


def spans(row, name):
    ready = np.zeros(len(row["t"]), dtype=bool)
    for run in row["groups"]:
        ready[run] = True
    label_map = {"tap": 1, "after_hold": 2, "quiet": 3}
    for old, tag, lo, hi, weight in hold.example_spans(name, row["refs"]):
        idx = np.flatnonzero(ready & (lo <= row["t"]) & (row["t"] <= hi))
        if len(idx):
            yield (0 if old else label_map[tag]), idx, weight


def assemble(streams, names, kind):
    windows, hidden, target, weight = [], [], [], []
    counts = Counter()
    for name in names:
        row = streams[name]
        for label, indices, strength in spans(row, name):
            points = indices[np.linspace(0, len(indices) - 1, min(12, len(indices)), dtype=int)]
            windows.append(row[kind][points])
            hidden.append(row["50ms"][points])
            target.extend([label] * len(points))
            weight.extend([strength / len(points)] * len(points))
            counts[TARGETS[label] + "_spans"] += 1
    return (np.concatenate(windows), np.concatenate(hidden), np.asarray(target, dtype=np.int64),
            np.asarray(weight, dtype=np.float32), dict(counts))


class HoldDetector(nn.Module):
    def __init__(self):
        super().__init__()
        self.first = nn.Conv1d(18, 20, 3)
        self.second = nn.Conv1d(20, 20, 3, dilation=2)
        self.output = nn.Sequential(nn.Linear(64, 24), nn.LayerNorm(24), nn.SiLU(), nn.Linear(24, 4))

    def forward(self, windows, hidden):
        bins = windows.reshape(-1, 12, 18).transpose(1, 2)
        h = F.silu(self.first(F.pad(bins, (2, 0))))
        h = F.silu(self.second(F.pad(h, (4, 0))))
        return self.output(torch.cat((hidden, h[..., -1], h[..., -6:].mean(-1)), dim=1))


def fit_detector(fold, streams, roles, kind, anchor):
    train = assemble(streams, roles["train"], kind)
    val = assemble(streams, roles["val"], kind)
    norm = tuple(part for x in train[:2] for part in (x.mean(0), x.std(0).clip(min=1e-4)))

    def normalize(data):
        x, h, y, w, _ = data
        mx, sx, mh, sh = norm
        return tuple(map(torch.from_numpy, ((x - mx) / sx, (h - mh) / sh, y, w)))

    tx, th, ty, tw = normalize(train)
    vx, vh, vy, vw = normalize(val)
    counts = np.bincount(train[2], weights=train[3], minlength=4)
    assert min(counts) > 0
    cw = torch.tensor(counts.sum() / (4 * counts), dtype=torch.float32)
    torch.manual_seed(318)
    rand = torch.Generator().manual_seed(319)
    model = HoldDetector()
    opt = torch.optim.AdamW(model.parameters(), lr=.0015, weight_decay=.002)
    best, history, weights = float("inf"), [], None
    for epoch in range(1, 25):
        model.train()
        for ids in torch.randperm(len(ty), generator=rand).split(96):
            logits = model(tx[ids], th[ids])
            loss = F.cross_entropy(logits, ty[ids], weight=cw, reduction="none")
            opt.zero_grad(set_to_none=True)
            ((loss * tw[ids]).sum() / tw[ids].sum()).backward()
            opt.step()
        model.eval()
        with torch.inference_mode():
            loss = F.cross_entropy(model(vx, vh), vy, weight=cw, reduction="none")
            cost = float((loss * vw).sum() / vw.sum())
        assert np.isfinite(cost)
        history.append(cost)
        if cost < best - 1e-5:
            best, epoch_best = cost, epoch
            weights = {k: v.detach().clone() for k, v in model.state_dict().items()}
        if epoch - epoch_best >= 5:
            break
    model.load_state_dict(weights)
    torch.save(dict(state=weights, norm=tuple(map(torch.from_numpy, norm)), kind=kind,
                    rest_anchor=torch.from_numpy(anchor), rest_seconds=CALIBRATION_SECONDS),
               OUT / f"{fold}_{kind}.pt")
    return model, norm, dict(history=history, best_epoch=epoch_best, train=train[-1], val=val[-1])


def probabilities(model, norm, row, kind):
    mx, sx, mh, sh = norm
    x = torch.from_numpy((row[kind] - mx) / sx)
    h = torch.from_numpy((row["50ms"] - mh) / sh)
    with torch.inference_mode():
        return torch.cat([model(a, b).softmax(1) for a, b in zip(x.split(2048), h.split(2048))]).numpy()


def diagnostic_spans(streams, names, scores):
    buckets = [[] for _ in TARGETS]
    for name in names:
        for label, idx, _ in spans(streams[name], name):
            buckets[label].append(float(scores[name][idx, 0].max()))
    return [np.asarray(values) for values in buckets]


def probe_activity(val, test):
    thresholds = sorted({1.01, *(float(s) for x in val for s in x)})
    lock = next(t for t in thresholds if all((x >= t).mean() <= .05 for x in val[1:]))
    return dict(threshold=lock, **{c: [int((x >= lock).sum()), len(x)] for c, x in zip(TARGETS, test)})


def candidate_frames(entry, setup, classes, *, decrease):
    trace, (primary, fallback) = dec.frames(entry, setup, classes)
    if not decrease:
        return trace, (primary, fallback)
    candidates = dec.candidates(trace, setup["enter"] - decrease, .45, classes)
    earlier = dec.confirm_events(trace, *candidates, setup["tap"], setup["hold"], classes)
    keep = []
    for i, _, label in zip(*earlier):
        activity = entry["hold_detector"][max(0, i-3):i+1, 0].mean()
        keep.append(classes[label] in hold.HOLD and activity >= .82 and entry["recovery"][i] < .65)
    accepted = np.asarray(keep, dtype=bool)
    merged = [np.r_[base, extra[accepted]] for base, extra in zip(primary, earlier)]
    order = np.argsort(merged[0], kind="stable")
    return trace, (tuple(column[order] for column in merged), fallback)


def independent_frames(entry, setup, classes, *, threshold):
    trace, (primary, fallback) = dec.frames(entry, setup, classes)
    if threshold is None:
        return trace, (primary, fallback)
    raw = entry["pools"][setup["pool"]][:, 3:5]
    mass = raw.sum(axis=1)
    share = raw.max(axis=1) / np.maximum(mass, 1e-8)
    joint = share * entry["hold_detector"][:, 0] * (mass >= .25) * (entry["recovery"] < .65)
    separate = SimpleNamespace(t=trace.t, prob=joint, best=3 + raw.argmax(axis=1),
                               activation=np.ones(len(joint)))
    proposal = dec.candidates(separate, threshold, .75, classes)
    confirmed = dec.confirm_events(separate, *proposal, setup["tap"], setup["hold"], classes)
    merged = [np.r_[base, extra] for base, extra in zip(primary, confirmed)]
    order = np.argsort(merged[0], kind="stable")
    # The original primary has priority when the two heads confirm on the same frame.
    unique = np.setdiff1d(confirmed[0], primary[0])
    trace.prob = trace.prob.copy()
    trace.prob[unique] = joint[unique]
    return trace, (tuple(x[order] for x in merged), fallback)


def outcomes(bank, names, negatives, cfg, setup, decrease=0., build=None):
    if build is None:
        build = partial(candidate_frames, decrease=decrease)
    score = hold.assisted_score(bank, names, cfg, setup, build, True)
    d2 = dec.negative_cases(bank, negatives, cfg, setup, frame_builder=build)
    d2_full = [hold.assisted_score(bank, [n], cfg, setup, build, False)["unmatched"] for n in negatives]
    misses = {}
    for name in names:
        trace, steps = build(bank[name], setup, cfg["classes"])
        events = dec.decisions(trace, steps, bank[name], setup, cfg["classes"])
        found, _ = match(trace.refs, events, cfg)
        existing = {(x["cls"], x["t_label"]) for x in found}
        misses[name] = [[r["cls"], r["t0"]] for r in trace.refs if (r["cls"], r["t0"]) not in existing]
    assert sum(map(len, misses.values())) == score["total"] - score["hit"]
    return dict(score=score, d2=d2, d2_full=d2_full, decrease=decrease, misses=misses)


def evaluate_proposals(fold):
    prior = vt.read_json(phase.OUT / f"{fold}.json")
    roles = prior["names"]
    negatives = vt.read_json(vt.OUTPUT / "sources.json")["negative"]
    names = roles["val"] + roles["test"] + negatives
    entries, classes = dec.load_model(fold, names)
    cfg = load_config(vt.V3 / "config.json")
    cfg["classes"] = classes
    streams, _ = read_inputs(fold, roles, negatives, classes)
    recovery.add_probabilities(entries, torch.load(recovery.OUT / f"{fold}.pt",
                                                 map_location="cpu", weights_only=True))
    entries = phase.replace_short_tcn(entries, streams)
    setup = dict(prior["results"]["baseline_50ms"]["config"], release_after_tap_for_hold=True)
    budget = dec.route(entries, roles["val"], cfg, setup, False)["unmatched"]
    results = {}
    for kind in ("fixed", "calibrated"):
        pkg = torch.load(OUT / f"{fold}_{kind}.pt", map_location="cpu", weights_only=True)
        assert pkg["rest_seconds"] == CALIBRATION_SECONDS
        model = HoldDetector().eval()
        model.load_state_dict(pkg["state"])
        norm = tuple(t.numpy() for t in pkg["norm"])
        bank = {n: dict(row, hold_detector=probabilities(model, norm, streams[n], kind))
                for n, row in entries.items()}
        keep = []
        for threshold in (None, .72, .78, .84):
            build = partial(independent_frames, threshold=threshold)
            val = hold.assisted_score(bank, roles["val"], cfg, setup, build, False)
            if val["unmatched"] <= budget:
                keep.append((threshold, val))
        chosen, _ = max(keep, key=lambda pair: (pair[1]["hit"], -pair[1]["unmatched"], pair[0] or 1.))
        for label, threshold in (("fixed", .78), ("val", chosen)):
            build = partial(independent_frames, threshold=threshold)
            row = outcomes(bank, roles["test"], negatives, cfg, setup, build=build)
            results[f"proposal_{kind}_{label}"] = dict(row, threshold=threshold)
            print(fold, kind, "proposal", label, threshold, row["score"]["hit"], row["score"]["unmatched"], flush=True)
    vt.write_json(OUT / f"{fold}_proposals.json", results)


def evaluate(fold):
    OUT.mkdir(parents=True, exist_ok=True)
    prior = vt.read_json(phase.OUT / f"{fold}.json")
    roles = prior["names"]
    negatives = vt.read_json(vt.OUTPUT / "sources.json")["negative"]
    names = roles["val"] + roles["test"] + negatives
    entries, classes = dec.load_model(fold, names)
    cfg = load_config(vt.V3 / "config.json")
    cfg["classes"] = classes
    streams, anchor = read_inputs(fold, roles, negatives, classes)
    recovery.add_probabilities(entries, torch.load(recovery.OUT / f"{fold}.pt",
                                                 map_location="cpu", weights_only=True))
    entries = phase.replace_short_tcn(entries, streams)
    setup = dict(prior["results"]["baseline_50ms"]["config"], release_after_tap_for_hold=True)
    base = outcomes(entries, roles["test"], negatives, cfg, setup, 0.)
    old = vt.read_json(hold.OUT / f"{fold}_assisted.json")["after_tap_veto"]["score"]
    assert (base["score"]["hit"], base["score"]["unmatched"]) == (old["hit"], old["unmatched"])
    results = {"baseline": base}
    training = {}
    budget = dec.route(entries, roles["val"], cfg, setup, False)["unmatched"]
    for kind in ("fixed", "calibrated"):
        model, norm, training[kind] = fit_detector(fold, streams, roles, kind, anchor)
        p = {name: probabilities(model, norm, streams[name], kind) for name in names}
        bank = {name: dict(row, hold_detector=p[name]) for name, row in entries.items()}
        chosen = []
        for decrease in DECREASES:
            build = partial(candidate_frames, decrease=decrease)
            val = hold.assisted_score(bank, roles["val"], cfg, setup, build, False)
            if val["unmatched"] <= budget:
                chosen.append((decrease, val))
        final, _ = max(chosen, key=lambda q: (q[1]["hit"], -q[1]["unmatched"], -q[0]))
        training[kind]["span_probe"] = probe_activity(diagnostic_spans(streams, roles["val"], p),
                                                      diagnostic_spans(streams, roles["test"], p))
        for suffix, decrease in (("fixed_decrease", .12), ("val_decrease", final)):
            results[f"{kind}_{suffix}"] = outcomes(bank, roles["test"], negatives, cfg, setup, decrease)
        print(fold, kind, "val decrease", final,
              {k: (r["score"]["hit"], r["score"]["unmatched"]) for k, r in results.items()}, flush=True)
    meta = {n: dict(seconds=round(streams[n]["calibration"][0], 3), gain=streams[n]["gain"],
                    valid_channels=int(streams[n]["calibration"][2].sum()),
                    margin_to_execution=streams[n].get("execution_margin"))
            for n in names}
    vt.write_json(OUT / f"{fold}.json", dict(results=results, training=training, calibration=meta))


def summarize():
    folds = [vt.read_json(OUT / f"{f}.json") for f in phase.FOLDS]
    paths = [OUT / f"{f}_proposals.json" for f in phase.FOLDS]
    if all(path.exists() for path in paths):
        for fold, path in zip(folds, paths):
            fold["results"].update(vt.read_json(path))
    summary = {}
    for key in folds[0]["results"]:
        rows = [f["results"][key] for f in folds]
        summary[key] = dict(sum_fused([r["score"] for r in rows]), d2_full=[r["d2_full"] for r in rows],
                            fold_counts=[(r["score"]["hit"], r["score"]["unmatched"]) for r in rows],
                            decreases=[r["decrease"] for r in rows])
        if "threshold" in rows[0]:
            summary[key]["proposal_thresholds"] = [r["threshold"] for r in rows]
        misses = {name.split("_")[1]: len([x for x in events if x[0] in hold.HOLD])
                  for row in rows for name, events in row["misses"].items()}
        summary[key]["hold_misses_by_wear"] = misses
        print(key, summary[key]["hit"], summary[key]["unmatched"], flush=True)
    summary["span_probes"] = {kind: {c: [sum(f["training"][kind]["span_probe"][c][i] for f in folds)
                                        for i in (0, 1)] for c in TARGETS} for kind in ("fixed", "calibrated")}
    assert (summary["baseline"]["hit"], summary["baseline"]["unmatched"]) == (444, 19)
    vt.write_json(OUT / "summary.json", summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--fold", choices=phase.FOLDS)
    mode.add_argument("--proposal-fold", choices=phase.FOLDS)
    mode.add_argument("--summary", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    if args.summary:
        summarize()
    elif args.proposal_fold:
        evaluate_proposals(args.proposal_fold)
    else:
        evaluate(args.fold)


if __name__ == "__main__":
    main()
