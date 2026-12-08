"""Test a short-waveform hold specialist and audit unmatched v3 events."""
from __future__ import annotations

import argparse
from collections import Counter
from functools import partial
from itertools import product

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

import v3_pareto_decode as dec
import v3_phase_sequence as phase
import v3_recovery_veto as recovery
import v3_temporal_train as vt
from common import load_config
from evaluate import match
from guided import parse_trials
from v3_gcn_experiment import sum_fused
from v3_onset_experiment import V3_RAW, trials_for

OUT = vt.OUTPUT / "hold_specialist"
KINDS = ("features", "waveform", "waveform_hard")
HOLD = ("pinch", "clutch_thumb_ring")
HOLD_COLUMNS = slice(3, 5)
OTHER_COLUMNS = (0, 1, 2, 5)


def example_spans(name, refs):
    for trial, ref, source in trials_for(name, refs):
        start, end = ref["t0"], ref["t1"]
        quiet_end = min(trial["p1"] - .40, start - .30)
        yield 0, "quiet", trial["p0"] + .65, quiet_end, .9
        if source == "verified_key_pair":
            yield HOLD.index(ref["cls"]) + 1, ref["cls"], start + .18, end - .12, 1.
            yield 0, "after_hold", end + .22, min(end + .94, trial["end"] - .15), .65
        else:
            yield 0, "tap", start + .08, min(end, start + .50), .65


def examples(streams, names, refs, use_hard=False):
    features, raw, labels, weights = [], [], [], []
    counts = Counter()
    for name in names:
        row = streams[name]
        ready = np.zeros(len(row["t"]), dtype=bool)
        for group in row["groups"]:
            ready[group] = True
        for target, tag, lo, hi, weight in example_spans(name, refs[name]):
            rows = np.flatnonzero(ready & (lo <= row["t"]) & (row["t"] <= hi))
            if not len(rows):
                continue
            selected = rows[np.linspace(0, len(rows) - 1, min(12, len(rows)), dtype=int)]
            if use_hard and target == 0 and tag != "tap":
                score = row["50ms_p"][rows, HOLD_COLUMNS].sum(axis=1)
                hard = rows[np.argsort(-score, kind="stable")[:4]]
                selected = np.unique(np.r_[selected, hard])
            features.append(row["50ms"][selected])
            raw.append(row["raw"][selected])
            labels.extend([target] * len(selected))
            # Keep trial and span weights stable when adding more negative frames.
            weights.extend([weight / len(selected)] * len(selected))
            counts[tag] += len(selected)
    return (np.concatenate(features), np.concatenate(raw), np.asarray(labels, dtype=np.int64),
            np.asarray(weights, dtype=np.float32), dict(counts))


class HoldSpecialist(nn.Module):
    def __init__(self, use_raw):
        super().__init__()
        self.wave = nn.Sequential(nn.Conv1d(9, 12, 7, stride=3), nn.ReLU(),
                                  nn.Conv1d(12, 12, 3, dilation=2), nn.ReLU()) if use_raw else None
        self.classifier = nn.Sequential(nn.Linear(48 if use_raw else 24, 24),
                                        nn.LayerNorm(24), nn.SiLU(), nn.Linear(24, 3))

    def forward(self, features, raw):
        if self.wave is not None:
            wave = self.wave(raw.transpose(1, 2))
            features = torch.cat((features, wave.mean(dim=2), wave[:, :, -1]), dim=1)
        return self.classifier(features)


def train(fold, kind, streams, roles, refs):
    tx, tr, ty, tw, count = examples(streams, roles["train"], refs, kind == "waveform_hard")
    vx, vr, vy, vw, val_count = examples(streams, roles["val"], refs)
    use_raw = kind != "features"
    mu, sd = tx.mean(0), tx.std(0).clip(min=1e-4)
    raw_scale = np.sqrt(np.mean(tr ** 2, axis=(0, 1))).clip(min=1e-4)
    train_x, train_r, train_y, train_w = map(torch.from_numpy, ((tx - mu) / sd, tr / raw_scale, ty, tw))
    val_x, val_r, val_y, val_w = map(torch.from_numpy, ((vx - mu) / sd, vr / raw_scale, vy, vw))
    assert len(np.unique(ty)) == len(np.unique(vy)) == 3
    counts = np.bincount(ty, weights=tw)
    class_w = torch.tensor(counts.sum() / (3 * counts), dtype=torch.float32)
    torch.manual_seed(318)
    rng = torch.Generator().manual_seed(319)
    gain_rng = torch.Generator().manual_seed(320)
    model = HoldSpecialist(use_raw)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.002, weight_decay=.002)
    history, best, weights = [], float("inf"), None
    for epoch in range(1, 26):
        model.train()
        for i in torch.randperm(len(ty), generator=rng).split(96):
            wave = train_r[i]
            if use_raw:
                gain = torch.empty((len(i), 1, 1)).uniform_(-.35, .35, generator=gain_rng)
                channel_gain = torch.empty((len(i), 1, 9)).uniform_(-.14, .14, generator=gain_rng)
                wave = wave * torch.exp(gain + channel_gain)
            loss = F.cross_entropy(model(train_x[i], wave), train_y[i], weight=class_w, reduction="none")
            optimizer.zero_grad(set_to_none=True)
            (loss * train_w[i]).sum().div(train_w[i].sum()).backward()
            optimizer.step()
        model.eval()
        with torch.inference_mode():
            loss = F.cross_entropy(model(val_x, val_r), val_y, weight=class_w, reduction="none")
            current = float((loss * val_w).sum() / val_w.sum())
        assert np.isfinite(current)
        history.append(current)
        if current < best - 1e-5:
            best, best_epoch = current, epoch
            weights = {k: v.detach().clone() for k, v in model.state_dict().items()}
        if epoch - best_epoch >= 5:
            break
    model.load_state_dict(weights)
    torch.save(dict(state=weights, use_raw=use_raw, mean=torch.from_numpy(mu),
                    scale=torch.from_numpy(sd), raw_scale=torch.from_numpy(raw_scale)),
               OUT / f"{fold}_{kind}.pt")
    return model, (mu, sd, raw_scale), dict(train_counts=count, val_counts=val_count,
                                          history=history, best_epoch=best_epoch)


def predict(model, row, mu, sd, raw_scale):
    x = torch.from_numpy((row["50ms"] - mu) / sd)
    raw = torch.from_numpy(row["raw"] / raw_scale)
    with torch.inference_mode():
        p = torch.cat([model(a, b).softmax(1) for a, b in zip(x.split(2048), raw.split(2048))]).numpy()
    return p


def mix_hold(entry, expert, alpha, boost, pool):
    if alpha == 0 and boost == 0:
        return entry
    base = entry["pools"][pool]
    current = base[:, HOLD_COLUMNS]
    old_mass = current.sum(axis=1)
    expert_mass = expert[:, 1:].sum(axis=1)
    pair = current[:, 0] / np.maximum(old_mass, 1e-8)
    expert_pair = expert[:, 1] / np.maximum(expert_mass, 1e-8)
    # Alter the pinch/ring split only when the specialist also recognizes a hold.
    weight = alpha * np.clip((expert_mass - .4) / .5, 0, 1)
    pair = pair + weight * (expert_pair - pair)
    # The optional activation boost requires existing hold evidence and is inhibited
    # during likely recovery. No information from future samples enters this rule.
    support = np.clip((old_mass - .35) / .40, 0, 1) * (entry["recovery"] < .65)
    mass = old_mass + boost * support * np.maximum(expert_mass - old_mass, 0)
    changed = base.copy()
    changed[:, 3] = mass * pair
    changed[:, 4] = mass * (1 - pair)
    free_mass = base[:, OTHER_COLUMNS].sum(axis=1)
    correction = np.ones(len(base), dtype=base.dtype)
    np.divide(mass - old_mass, free_mass, out=correction, where=free_mass > 1e-7)
    correction[free_mass <= 1e-7] = 0
    if boost:
        changed[:, OTHER_COLUMNS] *= (1 - correction[:, None])
    np.testing.assert_allclose(changed.sum(axis=1), 1, rtol=0., atol=1e-5)
    assert changed.min() >= -1e-6
    return dict(entry, pools=dict(entry["pools"], **{pool: changed}))


def modified(entries, p, alpha, boost, setup):
    return {name: mix_hold(row, p[name], alpha, boost, setup["pool"]) for name, row in entries.items()}


def miss_reason(ref, row, trace, steps, events, cfg, setup):
    lo, hi = ref["t0"] - cfg["eval"]["match_pre_s"], ref["t1"] + cfg["eval"]["match_post_s"]
    within = (lo <= trace.t) & (trace.t <= hi)
    correct = cfg["classes"].index(ref["cls"])
    during = [ev["cls"] for ev in events if lo <= ev["t"] <= hi]
    candidates = [int(i) for i, _, label in zip(*steps[0])
                  if label == correct and lo <= trace.t[i] <= hi]
    correct_winner = within & (trace.best == correct)
    pool = row["pools"][setup["pool"]]
    if candidates:
        reason = "confirmed_candidate_blocked"
    elif during:
        reason = "wrong_event_in_interval"
    elif not correct_winner.any():
        reason = "target_never_wins"
    elif not np.any(correct_winner & (trace.prob >= setup["enter"])):
        reason = "below_entry_threshold"
    else:
        reason = "insufficient_confirmation"
    return dict(reason=reason, emitted_classes=during, max_target=float(pool[within, correct].max()),
                max_hold=float(pool[within, HOLD_COLUMNS].sum(axis=1).max()),
                max_rest_other=float(pool[within][:, [0, 5]].sum(axis=1).max()), **ref)


def audit(entries, names, cfg, setup):
    misses, outside = [], []
    for name in names:
        row = entries[name]
        trace, steps = dec.frames(row, setup, cfg["classes"])
        events = dec.decisions(trace, steps, row, setup, cfg["classes"])
        matched, unmatched = match(row["refs"], events, cfg)
        keys = {(m["cls"], m["t_label"]) for m in matched}
        misses.extend(dict(session=name, **miss_reason(ref, row, trace, steps, events, cfg, setup))
                      for ref in row["refs"] if (ref["cls"], ref["t0"]) not in keys)
        trials = [trial for trial in parse_trials(V3_RAW / name) if not trial["invalid"]]
        for event in unmatched:
            t = event["t"]
            pre, post = cfg["eval"]["match_pre_s"], cfg["eval"]["match_post_s"]
            if any(r["t0"] - pre <= t <= r["t1"] + post for r in row["refs"]):
                continue
            trial = next((x for x in trials if x["p0"] <= t < x["end"]), None)
            nearest = min(row["refs"], key=lambda r: min(abs(r["t0"] - t), abs(r["t1"] - t)))
            relative = "between_trials"
            if trial:
                relative = ("preparation" if t < trial["p1"] else
                            "execution" if t < trial["p2"] else "release_cue")
            i = int(np.argmin(np.abs(row["t"] - t)))
            outside.append(dict(session=name, phase_by_cue=relative, trial_action=trial["action"] if trial else None,
                                nearest=nearest, sec_from_nearest_offset=t - nearest["t1"],
                                recovery=float(row["recovery"][i]), **event))
    return dict(misses=misses, outside=outside)


def confusion_on_core(streams, p, names, refs):
    confusion = np.zeros((2, 2), dtype=np.int64)
    for name in names:
        row = streams[name]
        for target, _, lo, hi, _ in example_spans(name, refs[name]):
            if target:
                mask = (lo <= row["t"]) & (row["t"] <= hi)
                if mask.any():
                    scores = p[name][mask, 1:]
                    normalized = scores / scores.sum(axis=1, keepdims=True).clip(min=1e-8)
                    confusion[target - 1, normalized.mean(axis=0).argmax()] += 1
    return confusion.tolist()


def assisted_frames(entry, setup, classes, *, decrease, require_wave):
    trace, (primary, fallback) = dec.frames(entry, setup, classes)
    if not decrease:
        return trace, (primary, fallback)
    looser = dec.candidates(trace, setup["enter"] - decrease, .45, classes)
    confirmed = dec.confirm_events(trace, *looser, setup["tap"], setup["hold"], classes)
    keep = []
    for i, _, label in zip(*confirmed):
        if classes[label] not in HOLD or entry["recovery"][i] >= .65:
            keep.append(False)
            continue
        recent = int(np.searchsorted(trace.t, trace.t[i] - .72))
        onset = entry["q"][recent:i + 1, label].max()
        supported = (not require_wave or
                     entry["specialist"][max(0, i - 3):i + 1, label - 2].mean() >= .72)
        keep.append(onset >= .50 and supported)
    accepted = np.asarray(keep, dtype=bool)
    merged = [np.r_[base, new[accepted]] for base, new in zip(primary, confirmed)]
    order = np.argsort(merged[0], kind="stable")
    return trace, (tuple(column[order] for column in merged), fallback)


def assisted_score(entries, names, cfg, setup, builder, details):
    traces, events = [], []
    for name in names:
        entry = entries[name]
        trace, steps = builder(entry, setup, cfg["classes"])
        traces.append(trace)
        events.append(dec.decisions(trace, steps, entry, setup, cfg["classes"]))
    return dec.score(traces, events, cfg, details)


def assisted_replay(fold):
    prior = vt.read_json(phase.OUT / f"{fold}.json")
    roles = prior["names"]
    negatives = vt.read_json(vt.OUTPUT / "sources.json")["negative"]
    names = roles["val"] + roles["test"] + negatives
    entries, classes = dec.load_model(fold, names)
    cfg = load_config(vt.V3 / "config.json")
    cfg["classes"] = classes
    recovery.add_probabilities(entries, torch.load(recovery.OUT / f"{fold}.pt",
                                                 map_location="cpu", weights_only=True))
    streams = phase.read_streams(fold, names, classes)
    entries = phase.replace_short_tcn(entries, streams)
    pkg = torch.load(OUT / f"{fold}_waveform.pt", map_location="cpu", weights_only=True)
    model = HoldSpecialist(pkg["use_raw"]).eval()
    model.load_state_dict(pkg["state"])
    norm = tuple(pkg[key].numpy() for key in ("mean", "scale", "raw_scale"))
    for name in names:
        entries[name]["specialist"] = predict(model, streams[name], *norm)
    setup = prior["results"]["baseline_50ms"]["config"]
    budget = dec.route(entries, roles["val"], cfg, setup, False)["unmatched"]
    baseline = dec.route(entries, roles["test"], cfg, setup, False)
    unchanged = partial(assisted_frames, decrease=0., require_wave=False)
    assert assisted_score(entries, roles["test"], cfg, setup, unchanged, False) == baseline
    results = {}
    for mode, required in (("onset_only", False), ("onset_waveform", True)):
        validation = []
        for decrease in (0., .04, .08, .12):
            build = partial(assisted_frames, decrease=decrease, require_wave=required)
            val = assisted_score(entries, roles["val"], cfg, setup, build, False)
            if val["unmatched"] <= budget:
                validation.append((decrease, val))
        selected, val = max(validation, key=lambda result: (result[1]["hit"], -result[1]["unmatched"], -result[0]))
        for label, decrease in (("fixed", .08), ("val", selected)):
            builder = partial(assisted_frames, decrease=decrease, require_wave=required)
            score = assisted_score(entries, roles["test"], cfg, setup, builder, True)
            d2 = dec.negative_cases(entries, negatives, cfg, setup, frame_builder=builder)
            results[f"{mode}_{label}"] = dict(score=score, d2=d2, decrease=decrease,
                                               val=val if label == "val" else None)
            print(fold, mode, label, decrease, score["hit"], score["unmatched"], flush=True)
    # Exploratory follow-up from the error audit. It keeps the existing recovery
    # threshold and onset override, extending eligibility to a tap followed by a hold.
    extended = dict(setup, release_after_tap_for_hold=True)
    for key, decrease, config in (("baseline_replay", 0., setup), ("after_tap_veto", 0., extended),
                                  ("after_tap_veto_assisted", .08, extended)):
        builder = partial(assisted_frames, decrease=decrease, require_wave=False)
        score = assisted_score(entries, roles["test"], cfg, config, builder, True)
        d2 = dec.negative_cases(entries, negatives, cfg, config, frame_builder=builder)
        d2_full = {name: assisted_score(entries, [name], cfg, config, builder, False)["unmatched"]
                   for name in negatives}
        results[key] = dict(score=score, d2=d2, d2_full=d2_full, decrease=decrease)
        print(fold, key, score["hit"], score["unmatched"], d2_full, flush=True)
    vt.write_json(OUT / f"{fold}_assisted.json", results)


def evaluate(fold):
    OUT.mkdir(parents=True, exist_ok=True)
    prior = vt.read_json(phase.OUT / f"{fold}.json")
    roles = prior["names"]
    assert set(roles["train"]).isdisjoint(roles["val"] + roles["test"])
    negatives = vt.read_json(vt.OUTPUT / "sources.json")["negative"]
    names = roles["val"] + roles["test"] + negatives
    entries, classes = dec.load_model(fold, names)
    assert list(classes) == ["rest", *vt.TARGETS, "other"]
    cfg = load_config(vt.V3 / "config.json")
    cfg["classes"] = classes
    streams = phase.read_streams(fold, roles["train"] + names, classes)
    refs = {}
    for name in roles["train"] + roles["val"] + roles["test"]:
        with np.load(vt.OUTPUT / "replay" / f"{name}.npz") as replay:
            refs[name] = [dict(cls=str(c), t0=float(a), t1=float(b))
                          for c, (a, b) in zip(replay["labels"], replay["bounds"])]
    recovery.add_probabilities(entries, torch.load(recovery.OUT / f"{fold}.pt",
                                                 map_location="cpu", weights_only=True))
    entries = phase.replace_short_tcn(entries, streams)
    setup = prior["results"]["baseline_50ms"]["config"]
    baseline = phase.outcome(entries, roles["test"], negatives, cfg, setup)
    archived = prior["results"]["baseline_50ms"]["score"]
    assert tuple(baseline["score"][key] for key in ("hit", "unmatched")) == (
        archived["hit"], archived["unmatched"])
    cases = audit(entries, roles["test"], cfg, setup)
    assert len(cases["misses"]) == baseline["score"]["total"] - baseline["score"]["hit"]
    assert len(cases["outside"]) == baseline["score"]["extra_types"].get("outside", 0)
    vt.write_json(OUT / f"{fold}_baseline_cases.json", cases)
    print(fold, "baseline hold misses",
          dict(Counter(x["reason"] for x in cases["misses"] if x["cls"] in HOLD)), flush=True)
    results = dict(baseline=baseline)
    training = {}
    budget = dec.route(entries, roles["val"], cfg, setup, False)["unmatched"]
    configs = list(product((0., .35, .65), (0., .30, .55)))
    for kind in KINDS:
        model, norm, training[kind] = train(fold, kind, streams, roles, refs)
        p = {name: predict(model, streams[name], *norm) for name in names}
        validation = []
        val_base = {name: entries[name] for name in roles["val"]}
        for a, b in configs:
            variant = modified(val_base, p, a, b, setup)
            score = dec.route(variant, roles["val"], cfg, setup, False)
            if score["unmatched"] <= budget:
                validation.append(((a, b), score))
        # Prefer the unchanged baseline if two strengths tie on validation hits and triggers.
        selected, val = max(validation, key=lambda q: (q[1]["hit"], -q[1]["unmatched"], -sum(q[0])))
        for tag, strengths in (("split", (.65, 0.)), ("activation", (.65, .55)), ("val", selected)):
            outcome = phase.outcome(modified(entries, p, *strengths, setup), roles["test"], negatives, cfg, setup)
            results[f"{kind}_{tag}"] = dict(outcome, strengths=strengths, validation=val if tag == "val" else None)
        training[kind]["heldout_pair_confusion"] = confusion_on_core(streams, p, roles["test"], refs)
        print(fold, kind, "fixed/selected", [(k, results[f"{kind}_{k}"]["score"]["hit"],
              results[f"{kind}_{k}"]["score"]["unmatched"]) for k in ("split", "activation", "val")],
              "validation", selected, flush=True)
        vt.write_json(OUT / f"{fold}.json", dict(results=results, training=training, validation_budget=budget))


def summarize():
    folds = [vt.read_json(OUT / f"{f}.json") for f in phase.FOLDS]
    summary = {}
    for key in folds[0]["results"]:
        rows = [f["results"][key] for f in folds]
        scores = [r["score"] for r in rows]
        summary[key] = dict(sum_fused(scores), d2=[r["d2"] for r in rows],
                            strengths=[r.get("strengths") for r in rows],
                            fold_counts=[(s["hit"], s["unmatched"]) for s in scores])
        print(key, summary[key]["hit"], summary[key]["unmatched"], summary[key]["per_class"], flush=True)
    assert (summary["baseline"]["hit"], summary["baseline"]["unmatched"]) == (444, 23)
    audit_rows = [vt.read_json(OUT / f"{f}_baseline_cases.json") for f in phase.FOLDS]
    cases = {k: [x for r in audit_rows for x in r[k]] for k in ("misses", "outside")}
    summary["baseline_audit"] = dict(
        hold_miss_reasons=dict(Counter(row["reason"] for row in cases["misses"] if row["cls"] in HOLD)),
        outside_by_cue=dict(Counter(row["phase_by_cue"] for row in cases["outside"])))
    summary["core_pair_confusion"] = {kind: np.sum(
        [f["training"][kind]["heldout_pair_confusion"] for f in folds], axis=0).tolist() for kind in KINDS}
    paths = [OUT / f"{f}_assisted.json" for f in phase.FOLDS]
    if all(path.exists() for path in paths):
        rows = [vt.read_json(path) for path in paths]
        summary["assisted_entry"] = {}
        for kind in rows[0]:
            values = [row[kind] for row in rows]
            summary["assisted_entry"][kind] = dict(sum_fused([value["score"] for value in values]),
                                                   decrease=[value["decrease"] for value in values],
                                                   d2=[value["d2"] for value in values],
                                                   d2_full=[value.get("d2_full") for value in values],
                                                   fold_counts=[(value["score"]["hit"], value["score"]["unmatched"])
                                                                for value in values])
    vt.write_json(OUT / "baseline_cases.json", cases)
    vt.write_json(OUT / "summary.json", summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--fold", choices=phase.FOLDS)
    mode.add_argument("--assisted-fold", choices=phase.FOLDS)
    mode.add_argument("--summary", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    if args.summary:
        summarize()
    elif args.assisted_fold:
        assisted_replay(args.assisted_fold)
    else:
        evaluate(args.fold)


if __name__ == "__main__":
    main()
