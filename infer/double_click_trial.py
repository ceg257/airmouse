"""F1-anchored double-click scoring and arbitration for the board trial.

实时链路：
  - observe(): 每 12 样本包推进特征；
  - offer_first(): F1 首击候选（anchor 为肌电时钟秒）；
  - step(): 数据到达 anchor + delay 后逐 horizon 打分，过阈值则确认双击，
    否则等 5 个 horizon 都评估完再发一次单击；超时由仲裁器兜底。

同一动作的迟到 F1 候选（anchor 与已结算/待结算候选相差 ≤ associate_ms）会被吸收，
避免第三击。F1 解码自身有 1.2s 冷却，所以正常两次操作不会被吸掉。
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import json
from math import isfinite

import numpy as np

from double_click_features import PairFeatures
from left_click_arbiter import LeftClickArbiter


ASSOCIATE_MS = 650


class SpectralPairModel:
    def __init__(self, path):
        with np.load(path, allow_pickle=False) as archive:
            meta = json.loads(str(archive["metadata_json"]))
            if (meta["split_rescue"] or meta["origin_groups"] != ["all"]
                    or meta["decision"]["name"] != "adaptive_f1_only"):
                raise ValueError("Use the F1-only spectral checkpoint for this trial")
            self.threshold = float(meta["threshold"])
            self.early_penalty = float(meta["decision"]["early_penalty"])
            self.cap_ms = int(meta["cap_ms"])
            if (
                not isfinite(self.threshold) or not isfinite(self.early_penalty)
                or self.cap_ms != 336 or meta["active_slots"] != [0, 1, 2, 3, 4]
            ):
                raise ValueError("Unexpected double-click thresholds or horizons")
            self.ticks = tuple(meta["delay_ticks"][j] for j in meta["active_slots"])
            if self.ticks != (6, 8, 10, 12, 14):
                raise ValueError("Unexpected double-click offsets")
            self.models = []
            for slot in meta["active_slots"]:
                pair = []
                for k in (0, 1):
                    stem = f"all_delay_{slot}_svm_{k}"
                    mean, scale, support, dual, gamma, intercept = (
                        archive[f"{stem}_{key}"] for key in ("mean", "scale", "support", "dual", "gamma", "intercept")
                    )
                    if (
                        mean.shape != (205,) or scale.shape != (205,)
                        or support.shape != (len(dual), 205) or gamma.ndim or intercept.ndim
                        or not all(np.isfinite(v).all() for v in (mean, scale, support, dual, gamma, intercept))
                        or np.any(scale <= 0) or gamma <= 0
                    ):
                        raise ValueError("Invalid double-click SVM arrays")
                    pair.append((mean, scale, support, dual, gamma, intercept))
                self.models.append(tuple(pair))

    def margin(self, slot, vector):
        scores = []
        for mean, scale, support, dual, gamma, intercept in self.models[slot]:
            standard = np.clip((vector - mean) / scale, -6., 6.)
            diff = support - standard
            scores.append(np.exp(-gamma * np.einsum("ij,ij->i", diff, diff)) @ dual + intercept)
        return float(np.mean(scores) - self.early_penalty * (18 - self.ticks[slot]) / 12)


@dataclass
class Candidate:
    anchor: float
    episode: str
    slot: int = 0


class BufferedLeftClick:
    """Keep sensor-prefix timing distinct from host-side dispatch deadlines."""

    def __init__(self, model):
        self.model = model
        self.reset()

    def reset(self):
        self.features = PairFeatures()
        self.aux_times = deque(maxlen=96)
        self.aux_values = deque(maxlen=96)
        self.last_sample = None
        self.arbiter = LeftClickArbiter(decision_ms=self.model.cap_ms, pair_gap_ms=48)
        self.pending = None
        self.settled_anchors = deque(maxlen=16)
        self.absorbed = 0

    @property
    def deadline(self):
        return self.arbiter.next_deadline

    def cancel(self, wall_ms):
        self.arbiter.reset(wall_ms)
        self.pending = None

    def observe(self, raw, filtered, stamp, auxiliary_times=(), auxiliary_values=()):
        self.features.push(raw, filtered, stamp)
        self.last_sample = stamp
        self.aux_times.extend(auxiliary_times)
        self.aux_values.extend(auxiliary_values)

    def _same_movement(self, anchor_ms):
        if self.pending is not None:
            pending_ms = round(self.pending.anchor * 1000)
            if abs(anchor_ms - pending_ms) <= ASSOCIATE_MS:
                return True
        return any(abs(anchor_ms - older) <= ASSOCIATE_MS for older in self.settled_anchors)

    def offer_first(self, anchor, wall_ms):
        """返回 True=已吸收为同一动作；False=新候选（或已有 pending）。"""
        anchor_ms = round(anchor * 1000)
        if self._same_movement(anchor_ms):
            self.absorbed += 1
            return True
        if self.pending is not None:
            return False
        latest = anchor if self.last_sample is None else self.last_sample
        already_observed_ms = max(0, round((latest - anchor) * 1000))
        # A packet currently being processed may land just after the
        # nominal deadline. Bound wall waiting from the actual F1 arrival.
        wait_ms = min(self.model.cap_ms, max(0, self.model.cap_ms - already_observed_ms + 24))
        episode = str(anchor_ms)
        self.arbiter.offer(episode, "f1", wall_ms, wait_ms)
        if self.arbiter.next_deadline is not None:
            self.pending = Candidate(anchor, episode)
        return False

    def step(self, clock):
        state = self.pending
        scores = []
        evaluated = 0
        if state is not None and self.last_sample is not None and self.aux_times:
            confirmed = False
            while state.slot < len(self.model.ticks):
                tick = self.model.ticks[state.slot]
                if self.last_sample + 1e-6 < state.anchor + tick * .024:
                    break
                slot = state.slot
                state.slot += 1
                vector = self.features.vector(state.anchor, tick, np.asarray(self.aux_times),
                                              np.asarray(self.aux_values))
                if vector is None:
                    break
                evaluated += 1
                margin = self.model.margin(slot, vector)
                scores.append((state.episode, tick * 24, margin))
                if margin >= self.model.threshold:
                    self.arbiter.confirm_double(state.episode, "f1", clock())
                    confirmed = True
                    break
            if not confirmed and evaluated == len(self.model.ticks):
                self.arbiter.confirm_single(state.episode, clock())
        self.arbiter.advance(clock())
        ready = self.arbiter.drain()
        for request in ready:
            try:
                self.settled_anchors.append(int(request.episode))
            except (TypeError, ValueError):
                pass
        if ready:
            self.pending = None
        return ready, scores
