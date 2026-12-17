"""P01 only. Input: consecutive 12 x 9 raw EMG packets, 500 Hz."""
from collections import deque
from pathlib import Path

import numpy as np
from scipy.signal import lfilter
import torch
from torch import nn

CLASSES = ["bg", "index_click", "index_double_click", "middle_click", "pinch", "clutch_thumb_ring"]


class Residual(nn.Module):
    def __init__(self, dilation):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(32, 32, 3, dilation=dilation, padding=dilation),
            nn.BatchNorm1d(32), nn.SiLU(), nn.Conv1d(32, 32, 3, padding=1),
            nn.BatchNorm1d(32))

    def forward(self, x):
        return nn.functional.silu(self.net(x) + x)


class TCN(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(27, 32, 5, padding=2), nn.BatchNorm1d(32), nn.SiLU(),
            nn.AvgPool1d(2), Residual(1), Residual(3), nn.AvgPool1d(2))
        self.fc = nn.Sequential(nn.AdaptiveAvgPool1d(6), nn.Flatten(),
                                nn.Dropout(.3), nn.Linear(192, 6))

    def forward(self, x):
        return self.fc(self.net(x))


class Rearm:
    def __init__(self, fixed720=False):
        self.fixed720 = fixed720
        self.age = 30 if fixed720 else 12
        self.armed = True
        self.idle = self.run = 0
        self.cls = -1

    def step(self, p):
        self.age += 1
        self.idle = self.idle + 1 if p[0] >= .70 else 0
        if self.idle >= 3:
            self.armed = True
        k = int(np.argmax(p))
        self.run = (self.run + 1 if k == self.cls else 1) if k and p[k] >= .90 else 0
        self.cls = k
        ready = self.age >= 30 if self.fixed720 else self.armed and self.age >= 12
        if ready and self.run >= 3:
            self.armed = False
            self.age = 0
            return k


class ClickRecall(Rearm):
    def __init__(self):
        super().__init__(True)

        self.mode = None
        self.pinch_latched = False
        self.low_frames = 0
        self.direct_votes = deque(maxlen=6)
        self.pinch_votes = deque(maxlen=3)
        self.clear_evidence()

    def clear_evidence(self):
        self.direct_votes.clear()
        self.pinch_votes.clear()
        self.pinch_until = -1.
        self.support = 0.
        self.last_score = None
        self.run = 0
        self.cls = -1

    def step_pair(self, p, quiet, mode=None, stamp=None):
        self.reason = None
        if mode is not None:
            if mode != self.mode or (self.last_score is not None and
                                     not 0 < stamp - self.last_score <= .085):
                self.clear_evidence()
            self.mode = mode
            self.last_score = stamp
            if self.pinch_latched:
                self.low_frames = self.low_frames + 1 if max(p[4], quiet[4]) < .40 else 0
                if self.low_frames >= 2:
                    self.pinch_latched = False
                elif p[5] < .90 and p[3] < .90:
                    self.age += 1
                    self.run = 0
                    return
            # The quiet branch alone must never toggle a mode. Require a
            # sustained burst, corroborated by the primary window in that burst.
            # Do not carry the previous command's tail into the next click.
            if self.age + 1 >= 30 and quiet[4] >= .90:
                self.pinch_votes.append(float(p[4]))
                if len(self.pinch_votes) == 3 and max(self.pinch_votes) >= .50:
                    self.pinch_until = stamp + .60
                    self.support = max(self.pinch_votes)
            else:
                self.pinch_votes.clear()

            # Independent release does not require a subsequent click.
            # Keep entry/exit stricter than releasing an already held button.
            if mode in ("MOVE", "SCROLL", "DRAG") and self.age + 1 >= 30:
                if quiet[4] >= .90:
                    self.direct_votes.append((float(p[4]), float(quiet[4])))
                else:
                    self.direct_votes.clear()
                count, support = (5, .30) if mode == "DRAG" else (6, .75)
                votes = list(self.direct_votes)[-count:]
                if len(votes) == count and max(x for x,_ in votes) >= support and p[5] < .9:
                    self.reason = dict(rule="pinch_direct", window_peak=max(x for x,_ in votes),
                                       quiet_min=min(y for _,y in votes))
                    self.clear_evidence()
                    self.pinch_latched = True
                    self.low_frames = 0
                    self.age = 0
                    return 4, self.reason["quiet_min"]

        # Preserve strong primary classifications. Rescue only weak click candidates.
        k = int(np.argmax(p))
        score = float(p[k])
        if not (k >= 3 and score >= .90):
            j = 1 + int(np.argmax(quiet[1:3]))
            if quiet[j] >= .75 and quiet[j] > max(p[1:3]):
                k, score = j, float(quiet[j])
        click = k in (1, 2)
        valid = k and score >= (.75 if click else .90)
        self.age += 1
        self.run = (self.run + 1 if self.cls == k else 1) if valid else 0
        self.cls = k
        release = mode == "DRAG" and k == 4
        if self.age >= 30 and self.run >= (2 if click or release else 3):
            if release:
                self.reason = dict(rule="pinch_primary_release", window_peak=score)
            if mode is not None:
                if click and stamp <= self.pinch_until:
                    self.reason = dict(rule="pinch_before_click", original=CLASSES[k],
                                       window_peak=self.support, click_score=score)
                    k, score = 4, self.support
                # An unusable click must not restart the release cooldown.
                if ((mode == "DRAG" and k in (1,2,3)) or
                        (mode == "SCROLL" and k == 3) or
                        (mode == "FROZEN" and k != 5) or
                        (mode == "BLOCKED" and k != 5)):
                    self.run = 0
                    return
                self.pinch_latched = k == 4
                self.low_frames = 0
                self.clear_evidence()
            self.age = 0
            return k, score


class P01:
    cfg = {"device": {"emg_hz": 500, "imu_hz": 200, "gap_ms": 60}, "classes": CLASSES}

    def __init__(self, fixed720=False, recall=False, stride=1):
        if stride not in (1, 2):
            raise ValueError("stride must be 1 or 2")
        self.stride = stride
        self.recall = recall
        self.fixed720 = fixed720
        self.nets = []
        for seed in (23, 43, 73):
            path = Path(__file__).resolve().parents[1] / "weights" / f"tcn_solo_{seed}.pt"
            net = TCN()
            net.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
            self.nets.append(net.eval())
        w = 2*np.pi*49.87/500
        h = np.sin(w)/16
        self.ba = ([1, -2*np.cos(w), 1], [1+h, -2*np.cos(w), 1-h])
        self.reset()

    def reset(self):
        self.decoder = Rearm(self.fixed720)
        if self.recall:
            from quiet_baseline import QuietBaseline
            self.quiet = QuietBaseline()
            self.decoder = ClickRecall()
        self.skipped = 0
        self.stage = "warmup"
        self.scores = None
        self.history = deque(maxlen=48)
        self.zi = np.zeros((2, 9))

    def _skip(self, stage):
        # Age is measured in 24 ms packets, never in network invocations.
        self.stage = stage
        self.skipped += 1
        self.decoder.age += 1
        if self.skipped >= 3 or stage == "expired":
            if self.recall:
                self.decoder.clear_evidence()
            self.decoder.run = self.decoder.idle = 0
            self.decoder.cls = -1

    @torch.inference_mode()
    def _predict(self, ref):
        w = torch.from_numpy(np.stack(self.history).T.copy())[None]
        relative = (w - w[:, :, :12].mean(2, keepdim=True)).clamp(-4, 5)
        if self.recall:
            stable = (w - torch.from_numpy(ref)[None, :, None]).clamp(-4, 5)
            relative = torch.cat([relative, stable])
        return torch.stack([net(relative).softmax(1) for net in self.nets]).mean(0).numpy()

    def push(self, raw, stamp, *, catch_up=False, valid=None, mode=None):
        self.scores = None
        x, self.zi = lfilter(*self.ba, raw, axis=0, zi=self.zi)
        x = x.astype('f')
        feature = np.concatenate([v.std(0) for v in (x, np.diff(x, axis=0), np.diff(x, n=2, axis=0))])
        self.history.append(np.log1p(feature))
        ref = self.quiet.step(self.history[-1]) if self.recall else None
        if len(self.history) < 48:
            return
        # All packets update filters, rolling features and the quiet reference.
        # Under load skip old network evaluations, never replay queued clicks.
        if catch_up:
            return self._skip("catch_up")
        if self.skipped + 1 < self.stride and self.stage != "warmup":
            return self._skip("stride")
        probs = self._predict(ref)
        if valid is not None and not valid():
            return self._skip("expired")
        self.skipped = 0
        self.stage = "scored"
        self.scores = probs.tolist()
        if self.recall:
            result = self.decoder.step_pair(*probs, mode=mode, stamp=stamp)
            if result:
                k, score = result
                event = dict(t=stamp, cls=CLASSES[k], prob=score)
                if self.decoder.reason:
                    event.update(self.decoder.reason)
                return event
        else:
            k = self.decoder.step(probs[0])
            if k:
                return dict(t=stamp, cls=CLASSES[k], prob=float(probs[0,k]))
