"""Replay one v3 shadow candidate from a recording or verify the release bundle."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "code" / "_build"))

import v3_causal_hold_detector as detector
import v3_pareto_decode as decode
import v3_recovery_veto as recovery
import v3_temporal_train as temporal
from common import features_batch, load_config
from dataset import read_emg
from v3_onset_experiment import OnsetTCN, scores_onset
from v3_temporal_prepare import CaptureFeatures

MEMBERS = ("fine", "coarse_seed43", "coarse_seed44", "coarse_channel")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


class ReplayModel:
    def __init__(self, fold):
        cfg = load_config(ROOT / "config.json")
        release = read_json(ROOT / "release.json")["folds"][fold]
        self.setup = release["decoder"]
        self.decrease = release["hold_entry_decrease"]
        self.models = []
        directory = ROOT / "weights" / fold

        def load(name):
            return torch.load(directory / f"{name}.pt", map_location="cpu", weights_only=True)

        for name in MEMBERS:
            pkg = load(name)
            if self.models and pkg["classes"] != cfg["classes"]:
                raise ValueError("Checkpoints disagree on class order")
            cfg["classes"] = pkg["classes"]
            model = temporal.TemporalNet(pkg["kind"], len(cfg["classes"])).eval()
            model.load_state_dict(pkg["state"])
            self.models.append((model, pkg["mean"].numpy(), pkg["scale"].numpy()))
        self.cfg = cfg
        self.onset_pkg = load("onset")
        if self.onset_pkg["classes"] != cfg["classes"]:
            raise ValueError("Onset checkpoint disagrees on class order")
        self.onset_model = OnsetTCN(len(cfg["classes"])).eval()
        self.onset_model.load_state_dict(self.onset_pkg["state"])
        self.recovery_pkg = load("recovery")
        self.recovery_model = recovery.architecture().eval()
        self.recovery_model.load_state_dict(self.recovery_pkg["state"])
        self.hold_pkg = load("hold")
        if self.hold_pkg["kind"] != "fixed":
            raise ValueError("This release expects the fixed-gain hold detector")
        self.hold_model = detector.HoldDetector().eval()
        self.hold_model.load_state_dict(self.hold_pkg["state"])

    @torch.inference_mode()
    def events(self, coarse, fine, times, seconds):
        probabilities = []
        for i, (model, mean, scale) in enumerate(self.models):
            x = temporal.tensor_features(fine if i == 0 else coarse, mean, scale)
            hidden = torch.cat([model.sequence(part)[:, -1, :] for part in x.split(2048)])
            probabilities.append(model.head(hidden).softmax(1).numpy())
            if i == 0:
                fine_hidden = hidden
        onset = self.onset_pkg
        _, q = scores_onset(self.onset_model, coarse, onset["mean"].numpy(), onset["scale"].numpy())
        # Only the first four pool members are used by the published configurations.
        entry = decode.raw_sources(times, [], seconds, probabilities, q)
        if self.setup["pool"] not in {"mean", "geom70"}:
            raise ValueError("The published model supports the archived four-member pools")
        x, ready = recovery.causal_history(coarse, times)
        rec = self.recovery_pkg
        r = self.recovery_model((torch.from_numpy(x) - rec["mean"]) / rec["scale"]).ravel()
        entry["recovery"] = r.sigmoid().numpy()
        entry["recovery"][~ready] = 0.
        mean, scale, hidden_mean, hidden_scale = self.hold_pkg["norm"]
        x = (torch.from_numpy(fine.astype(np.float32)) - mean) / scale
        z = (fine_hidden - hidden_mean) / hidden_scale
        entry["hold_detector"] = torch.cat([self.hold_model(a, b).softmax(1)
                                           for a, b in zip(x.split(2048), z.split(2048))]).numpy()
        trace, steps = detector.candidate_frames(entry, self.setup, self.cfg["classes"], decrease=self.decrease)
        return decode.decisions(trace, steps, entry, self.setup, self.cfg["classes"])

    def replay(self, recording):
        samples, wave, _ = read_emg(recording, self.cfg)
        front = CaptureFeatures(self.cfg)
        block = self.cfg["device"]["emg_frame_samples"]
        for start in range(0, len(samples), block):
            stop = min(start + block, len(samples))
            front.push(wave[start:stop], samples[stop - 1])
        if not front.windows:
            return []
        windows = np.asarray(front.windows)
        coarse = features_batch(windows, 6)
        fine = features_batch(windows, 12)
        return self.events(coarse, fine, np.asarray(front.times), len(samples) / self.cfg["device"]["emg_hz"])


def check():
    for relative, expected in read_json(ROOT / "manifest.json").items():
        content = (ROOT / relative).read_bytes()
        if hashlib.sha256(content).hexdigest() != expected:
            raise ValueError(f"SHA-256 mismatch for {relative}")
    wave = np.random.default_rng(42).normal(0, 35, (65, 300, 9)).astype(np.float32)
    times = np.arange(len(wave)) * .04 + .60
    for fold in read_json(ROOT / "release.json")["folds"]:
        model = ReplayModel(fold)
        model.events(features_batch(wave, 6), features_batch(wave, 12), times, float(times[-1]))
        print(f"{fold} checkpoint and inference OK")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    flags = parser.add_mutually_exclusive_group(required=True)
    flags.add_argument("--replay", type=Path)
    flags.add_argument("--check", action="store_true")
    parser.add_argument("--fold", choices=("f1", "f2", "f3"))
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    if args.check:
        check()
    elif not args.fold:
        parser.error("--replay requires --fold")
    else:
        print(json.dumps(ReplayModel(args.fold).replay(args.replay), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
