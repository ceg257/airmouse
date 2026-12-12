"""Resolve left-button intents and return native click requests on a host clock.

The caller assigns the same episode ID to scores and delayed F1 candidates
from one movement. All times are monotonic host milliseconds. Candidates at
the deadline are processed before advance() fires the timeout.
"""
from __future__ import annotations

from dataclasses import dataclass
from numbers import Integral


def milliseconds(value):
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise ValueError("Click timing must use integer milliseconds")
    return int(value)


@dataclass(frozen=True)
class ClickRequest:
    episode: str
    wall_ms: int
    count: int
    gap_ms: int
    origin: str

    def pulse_times(self):
        return tuple(self.wall_ms + i * self.gap_ms for i in range(self.count))


@dataclass
class Pending:
    first_deadline: int | None = None
    early_deadline: int | None = None


class LeftClickArbiter:
    def __init__(self, decision_ms=336, pair_gap_ms=48, retain_ms=2000):
        self.decision_ms, self.pair_gap_ms, self.retain_ms = (
            milliseconds(value) for value in (decision_ms, pair_gap_ms, retain_ms)
        )
        if min(self.decision_ms, self.pair_gap_ms, self.retain_ms) <= 0:
            raise ValueError("Click timing must be positive")
        self._clock = None
        self._pending = {}
        self._settled = {}
        self._ready = []
        self.absorbed_f1 = 0

    @property
    def next_deadline(self):
        return min((deadline for p in self._pending.values()
                    for deadline in (p.first_deadline, p.early_deadline) if deadline is not None), default=None)

    def offer(self, episode, origin, wall_ms, remaining_ms):
        if origin not in ("f1", "early"):
            raise ValueError(f"Unknown click origin: {origin}")
        remaining_ms = milliseconds(remaining_ms)
        self._tick(wall_ms, inclusive=False)
        prior = self._settled.get(episode)
        if prior is not None:
            if origin == "f1" and prior[1] == "expired_early":
                # A genuine F1 can still become a single after the early
                # branch expires. Repeated early callbacks cannot reopen it.
                self._settled.pop(episode)
            else:
                if origin == "f1" and prior[1] == "early":
                    self.absorbed_f1 += 1
                return
        deadline = wall_ms + min(max(remaining_ms, 0), self.decision_ms)
        state = self._pending.setdefault(episode, Pending())
        if origin == "f1" and state.first_deadline is None:
            state.first_deadline = deadline
        if origin == "early" and state.first_deadline is None and state.early_deadline is None:
            state.early_deadline = deadline

    def confirm_double(self, episode, origin, wall_ms):
        if origin not in ("f1", "early"):
            raise ValueError(f"Unknown click origin: {origin}")
        self._tick(wall_ms, inclusive=False)
        state = self._pending.get(episode)
        if state is None:
            return False
        if origin == "f1":
            if state.first_deadline is None:
                return False
        elif state.early_deadline is None or state.first_deadline is not None:
            return False
        self._settle(episode, wall_ms, 2, origin)
        return True

    def confirm_single(self, episode, wall_ms):
        self._tick(wall_ms, inclusive=False)
        state = self._pending.get(episode)
        if state is None or state.first_deadline is None:
            return False
        self._settle(episode, wall_ms, 1, "f1")
        return True

    def advance(self, wall_ms):
        self._tick(wall_ms, inclusive=True)

    def reset(self, wall_ms):
        self._set_clock(wall_ms)
        self._pending.clear()
        self._settled.clear()
        self._ready.clear()

    def drain(self):
        ready = tuple(self._ready)
        self._ready.clear()
        return ready

    def _set_clock(self, wall_ms):
        wall_ms = milliseconds(wall_ms)
        if self._clock is not None and wall_ms < self._clock:
            raise ValueError("Click clock moved backwards")
        self._clock = wall_ms

    def _tick(self, wall_ms, inclusive):
        self._set_clock(wall_ms)
        self._settled = {episode: item for episode, item in self._settled.items() if item[0] > wall_ms}
        for episode, state in list(self._pending.items()):
            expired_first = state.first_deadline is not None and (
                state.first_deadline < wall_ms or (inclusive and state.first_deadline == wall_ms)
            )
            if expired_first:
                self._settle(episode, wall_ms, 1, "timeout")
                continue
            expired_early = state.early_deadline is not None and (
                state.early_deadline < wall_ms or (inclusive and state.early_deadline == wall_ms)
            )
            if expired_early:
                state.early_deadline = None
                if state.first_deadline is None:
                    self._pending.pop(episode)
                    self._settled[episode] = wall_ms + self.retain_ms, "expired_early"

    def _settle(self, episode, wall_ms, count, origin):
        self._pending.pop(episode)
        self._settled[episode] = wall_ms + self.retain_ms, origin
        gap = self.pair_gap_ms if count == 2 else 0
        self._ready.append(ClickRequest(episode, wall_ms, count, gap, origin))
