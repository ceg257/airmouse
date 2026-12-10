"""Cache the frozen v3 inputs once for the temporal model comparison."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
V3 = ROOT / "versions/mlp_v3_20261207_v1"
DATA = ROOT / "数据集-重置版/v3_curated"
D2 = ROOT / "数据集_02/recordings_onset_v1"
OUTPUT = ROOT / "runs/v3_temporal_600"
sys.path.insert(0, str(V3 / "code"))
from common import features_batch, load_config
from dataset import discover, read_emg, read_intervals, session_windows
from infer_realtime import Pipeline

TARGETS = ("index_click", "middle_click", "pinch", "clutch_thumb_ring")


class CaptureFeatures(Pipeline):
    """Use the frozen pipeline's original windows and timestamps."""
    def __init__(self, cfg):
        self.windows = []
        self.times = []
        from types import SimpleNamespace

        predictor = SimpleNamespace(probs=self.collect, classes=["rest", *TARGETS, "other"])
        super().__init__(predictor, cfg)

    def collect(self, window):
        self.windows.append(window.copy())
        return None

    def _decode(self, probabilities, t):
        self.times.append(t)
        return None


def save_replay(session, cfg, destination, keep_labels):
    t, emg, _ = read_emg(session, cfg)
    capture = CaptureFeatures(cfg)
    block = cfg["device"]["emg_frame_samples"]
    for start in range(0, len(t), block):
        stop = min(start + block, len(t))
        capture.push(emg[start:stop], t[stop - 1])
    feats = features_batch(np.asarray(capture.windows), cfg["features"]["bins"])
    refs = [r for r in read_intervals(session, 0.0, cfg, x=emg, t=t) if r["label"] in TARGETS] if keep_labels else []
    np.savez(destination, x=feats, t=capture.times, labels=[r["label"] for r in refs],
             bounds=np.array([(r["t0"], r["t1"]) for r in refs], dtype=float).reshape(-1, 2),
             seconds=len(t) / cfg["device"]["emg_hz"])


def prepare(job):
    source, feature_dir, replay_dir, kind, bins = job
    cfg = load_config(V3 / "config.json")
    cfg["features"]["bins"] = bins
    assert cfg["window"]["window_samples"] % bins == 0
    assert cfg["labels"]["other_mode"] == "auto"
    assert not cfg["train"].get("balance_classes", False)
    assert not cfg["features"].get("bands") and not cfg["features"].get("corr")
    if kind in {"train_only", "both"}:
        uncapped = deepcopy(cfg)
        uncapped["train"].update(rest_cap_ratio=1_000_000, background_cap_no_action=1_000_000)
        w, y, stats = session_windows(source, uncapped, np.random.default_rng(cfg["train"]["seed"]))
        x = features_batch(w, bins) if len(w) else np.zeros((0, 18*bins), np.float32)
        names = np.asarray(stats.get("classes", []), dtype="U24")[y]
        np.savez(feature_dir / (source.name + ".npz"), x=x, names=names)
        del w
    if kind in {"both", "negative"}:
        save_replay(source, cfg, replay_dir / (source.name + ".npz"), kind == "both")
    return source.name


def apply_channel_gain(x, gain):
    scales = np.tile(gain, x.shape[1] // len(gain))
    return np.log1p(np.expm1(x) * scales).astype(np.float32)


def assemble(source_names, folder, split, cfg, seed, gains=None):
    """Replay v3's per-role RNG and cap on the same ordered window rows."""
    rng = np.random.default_rng(seed)
    features, names, by_session = [], [], {}
    for name in source_names:
        if name not in split:
            continue
        with np.load(folder / (name + ".npz")) as saved:
            sx, sy = saved["x"], saved["names"]
        count = int(np.sum(~np.isin(sy, ["rest", "other"])))
        cap = int(cfg["train"]["rest_cap_ratio"] * count) if count else cfg["train"]["background_cap_no_action"]
        keep = np.ones(len(sy), dtype=bool)
        for label in ("rest", "other"):
            rows = np.flatnonzero(sy == label)
            if len(rows) > cap:
                keep[rows] = False
                keep[rng.choice(rows, size=cap, replace=False)] = True
        sx, sy = sx[keep], sy[keep]
        if gains is not None:
            sx = apply_channel_gain(sx, gains[name])
        features.append(sx)
        names.append(sy)
        keys, freq = np.unique(sy, return_counts=True)
        by_session[name] = dict(zip(keys.tolist(), freq.tolist()))
    return np.concatenate(features), np.concatenate(names), by_session


def main():
    import json
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--bins", type=int, choices=(6, 12), default=6)
    args = parser.parse_args()
    out = OUTPUT if args.bins == 6 else OUTPUT / "highres_50ms"
    features, replay = out / "features", out / "replay"
    features.mkdir(parents=True, exist_ok=True)
    replay.mkdir(exist_ok=True)
    sources = discover(DATA)
    blocks = json.loads((D2 / "blocks.json").read_text(encoding="utf-8"))
    holdout = []
    for name, info in blocks.items():
        source = D2 / name
        if info["split"] == "holdout":
            with (source / "events.csv").open(encoding="utf-8-sig") as handle:
                import csv
                start = next(row for row in csv.DictReader(handle) if row["event"].endswith("session_start"))
            mode = json.loads(start["label"])["capture_mode"]
            if mode in {"rest", "distractor", "background"}:
                holdout.append(source)
    jobs = [(s, features, replay, "both" if "20261206" in s.name else "train_only", args.bins) for s in sources]
    jobs += [(s, features, replay, "negative", args.bins) for s in holdout]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for i, name in enumerate(pool.map(prepare, jobs), 1):
            print(f"prepared {i}/{len(jobs)} {name}", flush=True)
    (out / "sources.json").write_text(json.dumps(dict(curated=[s.name for s in sources],
                                                         negative=[p.name for p in holdout]), indent=2),
                                         encoding="utf-8")


if __name__ == "__main__":
    main()
