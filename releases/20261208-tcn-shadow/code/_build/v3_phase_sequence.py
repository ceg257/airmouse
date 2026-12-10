"""Compare causal phase models on the frozen v3 folds and candidate decoder."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence

import v3_pareto_decode as dec
import v3_recovery_veto as legacy
import v3_temporal_train as vt
from common import load_config
from dataset import read_emg
from v3_gcn_experiment import sum_fused
from v3_onset_experiment import V3_RAW, trials_for

OUT = vt.OUTPUT / "phase_sequence"
FINE = vt.OUTPUT / "highres_50ms"
PHASES = ("quiet", "start", "hold", "return")
FOLDS = ("f1", "f2", "f3")
VARIANTS = {
    "local_100ms": ("100ms", False, False),
    "gru_100ms": ("100ms", True, False),
    "local_50ms": ("50ms", False, False),
    "gru_50ms": ("50ms", True, False),
    "raw_local_50ms": ("50ms", False, True),
    "raw_gru_50ms": ("50ms", True, True),
}
RAW_SAMPLES = 50
STATE_WIDTH = 20


def prepare_session(name, source, cfg):
    with np.load(vt.OUTPUT / "replay" / f"{name}.npz") as saved:
        stamps = saved["t"]
    t, signal, segment = read_emg(source / name, cfg)
    end = np.searchsorted(t, stamps)
    np.testing.assert_array_equal(t[end], stamps)
    gap = cfg["device"]["gap_ms"] / 1000
    breaks = np.r_[True, (np.diff(t) > gap) | (np.diff(segment) != 0)]
    continuity = np.cumsum(breaks)
    last_reset = np.maximum.accumulate(np.where(breaks, np.arange(len(t)), 0))
    begin = end - RAW_SAMPLES + 1
    assert min(begin) >= 0
    raw = signal[begin[:, None] + np.arange(RAW_SAMPLES)]
    raw = (raw - raw.mean(axis=1, keepdims=True)).astype(np.float32)
    # Restart the phase state on a stream discontinuity. The frozen feature history
    # is safe to score once it contains a full window of post-gap data.
    ready = end - last_reset[end] + 1 >= cfg["window"]["window_samples"]
    np.savez(OUT / "waveforms" / f"{name}.npz", raw=raw, t=stamps,
             continuity=continuity[end], ready=ready)


def prepare():
    (OUT / "waveforms").mkdir(parents=True, exist_ok=True)
    cfg = load_config(vt.V3 / "config.json")
    with ThreadPoolExecutor(max_workers=4) as pool:
        jobs = [pool.submit(prepare_session, path.stem,
                            V3_RAW if (V3_RAW / path.stem / "emg.csv").is_file() else vt.D2, cfg)
                for path in sorted((vt.OUTPUT / "replay").glob("*.npz"))]
        for job in jobs:
            job.result()
    print(f"Aligned {len(jobs)} waveform sessions to the frozen replay", flush=True)


class PhaseNet(nn.Module):
    """Predict frame phase from a short-window TCN and optional stream memory."""

    def __init__(self, use_gru, use_raw):
        super().__init__()
        self.raw_tcn = nn.Sequential(
            nn.Conv1d(9, 12, 7, stride=3), nn.ReLU(),
            nn.Conv1d(12, 12, 3, dilation=2), nn.ReLU(),
        ) if use_raw else None
        self.project = nn.Sequential(nn.Linear(24 + (24 if use_raw else 0), STATE_WIDTH), nn.ReLU())
        self.gru = nn.GRU(STATE_WIDTH, STATE_WIDTH, batch_first=True) if use_gru else None
        self.readout = nn.Linear(STATE_WIDTH, len(PHASES))

    def local_features(self, features, raw):
        if self.raw_tcn is not None:
            batch, steps = features.shape[:2]
            wave = self.raw_tcn(raw.reshape(-1, RAW_SAMPLES, 9).transpose(1, 2))
            wave = torch.cat((wave.mean(dim=2), wave[:, :, -1]), dim=1).reshape(batch, steps, -1)
            features = torch.cat((features, wave), dim=2)
        return self.project(features)

    def forward(self, features, raw=None, state=None):
        hidden = self.local_features(features, raw)
        if self.gru is not None:
            hidden, state = self.gru(hidden, state)
        return self.readout(hidden), state


def phase_targets(name, t, refs):
    labels = np.full(len(t), -100, dtype=np.int64)
    weights = np.zeros(len(t), dtype=np.float32)
    if not (V3_RAW / name / "events.csv").is_file():
        return labels, weights
    for tr, ref, quality in trials_for(name, refs):
        start, end = ref["t0"], ref["t1"]
        verified = quality == "verified_key_pair"
        spans = [
            (0, tr["p0"] + .65, min(tr["p1"] - .40, start - .30), 1.),
            (1, start + .08, min(start + .28, end), 1. if verified else .6),
        ]
        if verified:
            spans += [(2, start + .50, end - .20, 1.),
                      (3, end + .22, min(end + .94, tr["end"] - .15), .7)]
        for label, lo, hi, weight in spans:
            rows = (lo <= t) & (t <= hi)
            assert np.all(labels[rows] == -100), (name, label)
            labels[rows] = label
            weights[rows] = weight
    return labels, weights


def read_streams(fold, names, classes):
    encoders = {}
    for tag, path, kind in (
        ("100ms", vt.OUTPUT / "gain_augmentation" / fold / "tcn.pt", "tcn"),
        ("50ms", FINE / fold / "tcn50.pt", vt.HIGHRES),
    ):
        pkg = torch.load(path, map_location="cpu", weights_only=True)
        assert pkg["classes"] == classes and pkg["gain_augmentation"] == vt.GAIN_AUG
        net = vt.TemporalNet(kind, len(classes)).eval()
        net.load_state_dict(pkg["state"])
        encoders[tag] = (net, pkg["mean"].numpy(), pkg["scale"].numpy())
    stems = {"100ms": vt.OUTPUT, "50ms": FINE}
    streams = {}
    for name in names:
        with np.load(OUT / "waveforms" / f"{name}.npz") as saved:
            t, raw, ready = saved["t"], saved["raw"], saved["ready"]
            jumps = np.diff(saved["continuity"]) != 0
        groups = np.split(np.arange(len(t)), np.flatnonzero(jumps | (np.diff(t) > .12)) + 1)
        group_source = [group[ready[group]] for group in groups if ready[group].any()]
        row = {"t": t, "raw": raw, "groups": group_source}
        for tag, (net, mean, scale) in encoders.items():
            with np.load(stems[tag] / "replay" / f"{name}.npz") as saved:
                np.testing.assert_array_equal(t, saved["t"])
                x = vt.tensor_features(saved["x"], mean, scale)
                refs = [{"cls": str(c), "t0": float(a), "t1": float(b)}
                        for c, (a, b) in zip(saved["labels"], saved["bounds"])]
            with torch.inference_mode():
                hidden = torch.cat([net.sequence(part)[:, -1, :] for part in x.split(2048)])
                row[tag] = hidden.numpy()
                row[tag + "_p"] = net.head(hidden).softmax(1).numpy()
        labels, weights = phase_targets(name, t, refs)
        labels[~ready] = -100
        weights[~ready] = 0
        row["labels"], row["weights"] = labels, weights
        streams[name] = row
    return streams


def phase_counts(streams, names):
    labels = np.concatenate([streams[name]["labels"] for name in names])
    return np.bincount(labels[labels >= 0], minlength=len(PHASES))


def batches(streams, names, tag, use_raw, mean, scale, raw_scale):
    output = []
    for name in names:
        row = streams[name]
        for group in row["groups"]:
            for start in range(0, len(group), 96):
                left = max(0, start - 24)
                indices = group[left:start + 96]
                weight = row["weights"][indices].copy()
                weight[:start - left] = 0
                if not weight.any():
                    continue
                feat = (row[tag][indices] - mean) / scale
                raw = torch.from_numpy(row["raw"][indices] / raw_scale) if use_raw else None
                output.append((torch.from_numpy(feat), raw, torch.from_numpy(row["labels"][indices]),
                               torch.from_numpy(weight)))
    return output


def batch_loss(model, data, class_weights):
    x, raw, labels, weight = zip(*data)
    r = pad_sequence(raw, batch_first=True) if raw[0] is not None else None
    y = pad_sequence(labels, batch_first=True, padding_value=-100)
    w = pad_sequence(weight, batch_first=True)
    logits, _ = model(pad_sequence(x, batch_first=True), r)
    loss = F.cross_entropy(logits.transpose(1, 2), y, reduction="none", weight=class_weights)
    return (w * loss).sum(), w.sum()


def phase_predictions(model, row, tag, mean, scale, raw_scale):
    out = np.zeros((len(row["t"]), len(PHASES)), dtype=np.float32)
    out[:, 0] = 1
    with torch.inference_mode():
        for group in row["groups"]:
            x = torch.from_numpy((row[tag][group] - mean) / scale)[None, :]
            r = (torch.from_numpy(row["raw"][group] / raw_scale)[None, :]
                 if model.raw_tcn is not None else None)
            logits, _ = model(x, r)
            out[group] = logits[0].softmax(1).numpy()
    return out


def check_streaming(model):
    with torch.inference_mode():
        x, wave = torch.randn(2, 13, 24), torch.randn(2, 13, RAW_SAMPLES, 9)
        full, _ = model(x, wave)
        first, state = model(x[:, :5], wave[:, :5])
        last, _ = model(x[:, 5:], wave[:, 5:], state)
        torch.testing.assert_close(torch.cat((first, last), dim=1), full, atol=1e-6, rtol=1e-5)
        changed = x.clone()
        changed[:, 5:] += 8
        wave[:, 5:] += 5
        changed_scores, _ = model(changed, wave)
        torch.testing.assert_close(changed_scores[:, :5], full[:, :5], atol=1e-6, rtol=1e-5)


def train_phase(fold, variant, streams, roles, *, model_factory=PhaseNet,
                model_seed=604, model_path=None):
    tag, use_gru, use_raw = VARIANTS[variant]
    features = np.concatenate([streams[n][tag] for n in roles["train"]])
    mean, scale = features.mean(0), features.std(0).clip(min=1e-4)
    raw_scale = np.ones(9, dtype=np.float32)
    if use_raw:
        second_moment = [np.mean(streams[n]["raw"] ** 2, axis=(0, 1)) for n in roles["train"]]
        raw_scale = np.sqrt(np.mean(second_moment, axis=0)).clip(min=1e-4)
    train = batches(streams, roles["train"], tag, use_raw, mean, scale, raw_scale)
    val_counts = phase_counts(streams, roles["val"])
    train_counts = phase_counts(streams, roles["train"])
    assert min(train_counts) > 0 and min(val_counts) > 0, (train_counts, val_counts)
    class_weights = torch.from_numpy((train_counts.sum() / (len(PHASES) * train_counts)).astype(np.float32))
    torch.manual_seed(model_seed)
    model = model_factory(use_gru, use_raw)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.002, weight_decay=.002)
    generator = torch.Generator().manual_seed(model_seed + 1)
    best, best_state, history = float("inf"), None, []
    for epoch in range(1, 21):
        model.train()
        for indices in torch.randperm(len(train), generator=generator).split(12):
            loss, weight = batch_loss(model, [train[i] for i in indices], class_weights)
            optimizer.zero_grad(set_to_none=True)
            (loss / weight).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 3.)
            optimizer.step()
        model.eval()
        loss_sum, weight_sum = 0., 0.
        for name in roles["val"]:
            row = streams[name]
            p = phase_predictions(model, row, tag, mean, scale, raw_scale)
            keep = row["weights"] > 0
            y, w = row["labels"][keep], row["weights"][keep]
            loss_sum -= np.sum(np.log(p[keep, y].clip(min=1e-7)) * w * class_weights.numpy()[y])
            weight_sum += w.sum()
        loss = float(loss_sum / weight_sum)
        assert np.isfinite(loss)
        history.append(loss)
        if loss < best - 1e-5:
            best, best_epoch = loss, epoch
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        if epoch - best_epoch >= 4:
            break
    model.load_state_dict(best_state)
    check_streaming(model)
    path = model_path if model_path is not None else OUT / f"{fold}_{variant}.pt"
    torch.save({"state": best_state, "encoder": tag, "use_gru": use_gru, "use_raw": use_raw,
                "mean": torch.from_numpy(mean), "scale": torch.from_numpy(scale),
                "raw_scale": torch.from_numpy(raw_scale), "phases": PHASES, "seed": model_seed}, path)
    print(fold, variant, "best phase epoch", best_epoch, "validation loss", round(best, 4), flush=True)
    train_info = dict(history=history, best_epoch=best_epoch, train_counts=train_counts.tolist(),
                      val_counts=val_counts.tolist(), parameters=sum(p.numel() for p in model.parameters()))
    return model, (tag, mean, scale, raw_scale), train_info


def replace_short_tcn(entries, streams):
    result = {}
    for name, entry in entries.items():
        row = streams[name]
        np.testing.assert_allclose(entry["models"][0], row["100ms_p"], atol=2e-6, rtol=1e-5)
        bank = [row["50ms_p"], *entry["models"][1:], entry["pools"]["calibrated"]]
        new = dec.raw_sources(entry["t"], entry["refs"], entry["sec"], bank, entry["q"])
        new["recovery"] = entry["recovery"]
        result[name] = new
    return result


def outcome(entries, names, negatives, cfg, setup):
    return dict(score=dec.route(entries, names, cfg, setup),
                d2=dec.negative_cases(entries, negatives, cfg, setup), config=setup)


def choose_release(entries, roles, cfg, setup, budget):
    options = []
    for threshold in (0., .45, .60, .70, .80, .90, .97):
        config = dict(setup, release=threshold)
        score = dec.route(entries, roles["val"], cfg, config, details=False)
        options.append((config, score))
    eligible = [option for option in options if option[1]["unmatched"] <= budget]
    return max(eligible, key=lambda x: (x[1]["hit"], -x[1]["unmatched"], x[0]["release"] > 0)) if eligible else None


def evaluate(fold):
    sources = vt.read_json(vt.OUTPUT / "sources.json")
    splits = vt.read_json(vt.DATA / f"splits_{fold}.json")
    roles = {role: [name for name in sources["curated"] if splits[name] == role
                    and (V3_RAW / name / "events.csv").is_file()] for role in ("train", "val", "test")}
    all_test = {n for n in sources["curated"] if splits[n] == "test"}
    assert set(roles["test"]) == all_test
    assert set(roles["train"]).isdisjoint(roles["val"] + roles["test"])
    negatives = sources["negative"]
    evaluation = roles["val"] + roles["test"] + negatives
    entries, classes = dec.load_model(fold, evaluation)
    cfg = load_config(vt.V3 / "config.json")
    cfg["classes"] = classes
    legacy.add_probabilities(entries, torch.load(legacy.OUT / f"{fold}.pt", map_location="cpu", weights_only=True))
    archived = vt.read_json(legacy.OUT / f"{fold}.json")["results"]["consensus_recovery"]
    setup = archived["config"]
    baseline = outcome(entries, roles["test"], negatives, cfg, setup)
    assert (baseline["score"]["hit"], baseline["score"]["unmatched"]) == (archived["score"]["hit"],
                                                                        archived["score"]["unmatched"])
    streams = read_streams(fold, roles["train"] + evaluation, classes)
    bases = {"100ms": entries, "50ms": replace_short_tcn(entries, streams)}
    budget = dec.route(entries, roles["val"], cfg, setup, details=False)["unmatched"]
    results = {"baseline_100ms": baseline,
               "baseline_50ms": outcome(bases["50ms"], roles["test"], negatives, cfg, setup)}
    for resolution, bank in bases.items():
        results["no_recovery_" + resolution] = outcome(
            bank, roles["test"], negatives, cfg, dict(setup, release=0.))
    training = {}
    for variant in VARIANTS:
        phase_model, args, info = train_phase(fold, variant, streams, roles)
        probabilities = {n: phase_predictions(phase_model, streams[n], *args) for n in evaluation}
        mixed = {n: dict(entry, recovery=probabilities[n][:, PHASES.index("return")])
                 for n, entry in bases[args[0]].items()}
        fixed = outcome(mixed, roles["test"], negatives, cfg, setup)
        selected = choose_release(mixed, roles, cfg, setup, budget)
        if selected:
            chosen, val_score = selected
            results[variant + "_val"] = dict(outcome(mixed, roles["test"], negatives, cfg, chosen),
                                              val=val_score)
        else:
            results[variant + "_val"] = None
        results[variant] = fixed
        confusion = np.zeros((len(PHASES), len(PHASES)), dtype=np.int64)
        for name in roles["test"]:
            y = streams[name]["labels"]
            valid = y >= 0
            np.add.at(confusion, (y[valid], probabilities[name][valid].argmax(1)), 1)
        info["test_proxy_confusion"] = confusion.tolist()
        training[variant] = info
        print(fold, variant, "fixed", fixed["score"]["hit"], fixed["score"]["unmatched"],
              "picked", selected[0]["release"] if selected else None, flush=True)
    vt.write_json(OUT / f"{fold}.json", dict(results=results, training=training, names=roles,
                                            val_budget=budget, phases=PHASES))


def summarize():
    folds = [vt.read_json(OUT / f"{f}.json") for f in FOLDS]
    summary = {}
    for key in folds[0]["results"]:
        rows = [r["results"][key] for r in folds]
        if any(r is None for r in rows):
            summary[key] = None
            continue
        scores = [r["score"] for r in rows]
        summary[key] = dict(sum_fused(scores), folds=[(s["hit"], s["unmatched"]) for s in scores],
                            release=[r["config"]["release"] for r in rows], d2=[r["d2"] for r in rows])
        print(key, summary[key]["hit"], summary[key]["unmatched"], summary[key]["release"], flush=True)
    assert (summary["baseline_100ms"]["hit"], summary["baseline_100ms"]["unmatched"]) == (442, 24)
    vt.write_json(OUT / "summary.json", summary)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--fold", choices=FOLDS)
    mode.add_argument("--prepare", action="store_true")
    mode.add_argument("--summary", action="store_true")
    args = p.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    if args.prepare:
        prepare()
    elif args.summary:
        summarize()
    else:
        evaluate(args.fold)


if __name__ == "__main__":
    main()
