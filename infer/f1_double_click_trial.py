"""Run the frozen F1 mouse with an opt-in, F1-anchored double-click branch."""
from __future__ import annotations

import argparse
from collections import deque
from ctypes import c_int, c_uint, c_ulong, c_void_p
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
from threading import Event, RLock
import time

import numpy as np
import torch

from double_click_trial import BufferedLeftClick, SpectralPairModel
from pinch_drag import DragSwitch
from rk_protocol import TYPE_EMG, TYPE_IMU, TcpSource


ROOT = Path(__file__).resolve().parents[1]
RELEASE = ROOT / "releases" / "20261208-tcn-shadow"
sys.path.insert(0, str(RELEASE))
from f1_live_click_cursor import CursorOutput, GestureWorker, smooth_deadzone
from replay import CaptureFeatures, ReplayModel, features_batch, scores_onset
from common import notch_iir
from v3_onset_experiment import DETECTION_CLASSES


SILENCE_MS = 120


def monotonic_ms():
    return time.monotonic_ns() // 1_000_000


SESSION = None


def trace(kind, **fields):
    fields.setdefault('host_ms', monotonic_ms())
    fields.setdefault('unix_ms', time.time_ns() // 1_000_000)
    if SESSION is not None:
        SESSION.add(kind, fields)
        if kind == "inference":
            return
    print(json.dumps({"event": kind, **fields}, ensure_ascii=False, default=str), flush=True)


class StreamGuard:
    """Require two advancing streams. Invalidate the session once per outage."""

    def __init__(self, reset, clock=monotonic_ms):
        self.reset, self.clock = reset, clock
        self.lock = RLock()
        self.clear()

    def clear(self):
        with self.lock:
            self.last = {}
            self.stamps = {}
            self.ready = False

    def fresh(self):
        with self.lock:
            now = self.clock()
            return all(k in self.last and now - self.last[k] < DragSwitch.STREAM_MS
                       for k in (TYPE_EMG, TYPE_IMU))

    def check(self, frame=None):
        if frame is not None and frame.kind not in (TYPE_EMG, TYPE_IMU):
            return False
        with self.lock:
            now = self.clock()
            lost = self.ready and not self.fresh()
            reason = "silence" if lost else "device_gap"
            packet_kind = getattr(frame, "kind", None)
            delta = None
            if frame is not None:
                previous = self.stamps.get(frame.kind)
                if previous is not None:
                    delta = frame.ts_ms - previous
                    limit = 240 if frame.kind == TYPE_IMU else 60
                    lost |= self.ready and (delta < 0 or delta > limit)
                    if delta == 0:
                        if not lost:
                            return False
                        frame = None
                if frame is not None and frame.kind == TYPE_EMG and frame.count != 12:
                    reason = "packet_shape"
                    lost |= self.ready
                    frame = None
            if lost:
                ages = {str(k): now - t for k,t in self.last.items()}
                # Keep the last device stamps across a silent interval. Replaying
                # the same stale packet must not reactivate either stream.
                self.last.clear()
            if frame is not None:
                self.stamps[frame.kind] = frame.ts_ms
                self.last[frame.kind] = self.clock()
            self.ready = self.fresh()
        # Never take the cursor/worker locks while holding the guard lock.
        if lost:
            trace("stream_reset", cause=reason, packet_kind=packet_kind, gap_ms=delta, age_ms=ages)
            self.reset()
        return self.ready


class TrialLive:
    def __init__(self, model, pair, dispatch, interval, modes, clock=monotonic_ms, log=trace,
                 drag=None, combined=False):
        if combined and drag is None:
            raise ValueError("combined mode requires a drag switch")
        self.combined = combined
        self.drag = drag
        self.model = model
        self.pair = pair
        self.dispatch, self.clock, self.log = dispatch, clock, log
        self.interval_ms = round(interval * 1000)
        self.right, self.pinch, self.clutch = modes
        self.frozen = self.scrolling = False
        self.on_mode = lambda frozen, scrolling: None
        self.last_right = -np.inf
        self.main_index = model.cfg["classes"].index("index_click")
        self.onset_index = DETECTION_CLASSES.index("index_click")
        self.reset()

    def reset(self, cause="reset", **fields):
        if getattr(self, 'last_stamp', None) is not None:
            self.log("pipeline_reset", cause=cause, **fields)
        if self.drag:
            self.drag.release(cause)
        if self.scrolling:
            self._scroll(False)
        if hasattr(self.model,"reset_trace"):
            self.model.reset_trace()
        if self.pair is None:
            self.model.reset()
        else:
            self.front = CaptureFeatures(self.model.cfg)
        self.history = deque(maxlen=150)
        if self.pair is not None:
            self.pair.reset()
        self.filter_state = None
        self.last_score_ms = None
        self.last_stamp = self.last_packet_ms = None
        self.samples = self.new_windows = 0
        self.processed = -np.inf
        self.last_left_anchor_ms = -np.inf

    def check_inference(self):
        # Called from the cursor thread under dispatch_lock even if torch is busy.
        last = self.last_score_ms
        if self.pair is not None or last is None:
            return
        age = self.clock() - last
        if age < DragSwitch.STREAM_MS or not (self.scrolling or (self.drag and self.drag.active)):
            return
        self.log("inference_stall", age_ms=age)
        if self.drag:
            self.drag.release("inference_stall")
        if self.scrolling:
            self._scroll(False)

    def _blocked(self):
        return self.frozen or (self.drag is not None and self.drag.blocks_clicks)

    def _scroll(self, enabled):
        self.scrolling = enabled
        self.on_mode(self.frozen, enabled)
        self.log("scroll", active=enabled)

    def _p01_mode(self):
        if not (self.combined and self.pair is None and self.model.recall):
            return None
        if self.frozen:
            return "FROZEN"
        if self.drag.active:
            return "DRAG"
        if self.drag.blocks_clicks:
            return "BLOCKED"
        return "SCROLL" if self.scrolling else "MOVE"

    def _scroll_intent(self, request, current):
        # Both the native down and the cursor mode change precede the next tick.
        combined_double = (request.origin == "p01" and request.count == 2
                           and self._p01_mode() == "SCROLL")
        if request.count != 1 and not combined_double:
            self.log("scroll_double_ignored", episode=request.episode)
            return
        if request.origin not in ("f1", "p01"):
            self.log("scroll_unconfirmed_ignored", episode=request.episode)
            return
        with self.drag.lock:
            if not self.scrolling or self._blocked() or not current():
                return
            self.drag.toggle(int(request.episode) / 1000,
                             lambda: current() and self._fresh(self.clock()))
            if self.drag.active:
                self._scroll(False)
                self.log("scroll_to_drag", episode=request.episode, count=request.count)

    def _send(self, button, count, gap, current, anchor_ms=None):
        now = self.clock()
        def allowed():
            return current() and not self._blocked() and self._fresh(self.clock())

        if not allowed():
            return
        interval_elapsed = (anchor_ms - self.last_left_anchor_ms) if button == 1 else (now - self.last_right)
        if interval_elapsed < self.interval_ms:
            self.log("operation_cooldown", button=button, count=count)
            return
        if not self.dispatch(button, count, gap, allowed):
            return
        if button == 1:
            self.last_left_anchor_ms = anchor_ms
        else:
            self.last_right = self.clock()

    def _fresh(self, now):
        return self.last_packet_ms is not None and now - self.last_packet_ms <= SILENCE_MS

    def timer(self, current):
        if self.pair is None:
            return
        now = self.clock()
        if not current() or self._blocked() or not self._fresh(now):
            if self.pair.pending is not None:
                self.log("candidate_cancel", episode=self.pair.pending.episode,
                         reason="stale_or_mode_change")
            self.pair.cancel(now)
            return
        requests, scores = self.pair.step(self.clock)
        for episode, prefix_ms, margin in scores:
            self.log("pair_score", episode=episode, prefix_ms=prefix_ms, margin=round(margin, 4))
        for request in requests:
            if self.combined and self.scrolling:
                self._scroll_intent(request, current)
                return
            self.log("left_request", episode=request.episode, count=request.count,
                     gap_ms=request.gap_ms, requested_ms=request.wall_ms, origin=request.origin)
            self._send(1, request.count, request.gap_ms, current, anchor_ms=int(request.episode))

    def push(self, frame, current=lambda: True, received_ms=None):
        device = self.model.cfg["device"]
        hz = device["emg_hz"]
        received_ms = self.clock() if received_ms is None else received_ms
        if not current():
            return
        if self.pair is not None and self.clock() - received_ms > SILENCE_MS:
            self.reset("queue_delay", wait_ms=self.clock()-received_ms)
            return
        if self.last_stamp is not None and not 0 < frame.ts_ms - self.last_stamp <= device["gap_ms"]:
            self.reset("emg_gap", gap_ms=frame.ts_ms-self.last_stamp)
        raw = frame.data[:, :frame.count].T
        if raw.shape != (12, 9):
            self.reset("packet_shape")
            self.log("unexpected_emg_packet", shape=list(raw.shape))
            return
        self.last_stamp, self.last_packet_ms = frame.ts_ms, received_ms
        if self.pair is None:
            self.samples += len(raw)
            stamp = (self.samples - 1) / hz
            start = self.clock()
            mode = self._p01_mode()
            def valid():
                return current() and self._fresh(self.clock()) and self._p01_mode() == mode
            event = self.model.push(raw, stamp, catch_up=start-received_ms >= 24,
                                    valid=valid, mode=mode)
            finished = self.clock()
            if self.model.stage == "scored":
                self.last_score_ms = finished
            detail = {}
            if SESSION is not None:
                d = self.model.decoder
                detail = dict(device_ms=int(frame.ts_ms), received_ms=received_ms,
                              interaction=mode, stage=self.model.stage, frames=len(self.model.history), run=d.run, candidate=d.cls,
                              age=d.age, armed=d.armed if not d.fixed720 else None,
                              scores=self.model.scores, proposal=event)
            self.log("inference", sample_s=stamp, wait_ms=start-received_ms,
                     compute_ms=finished-start, **detail)
            if event:
                if valid():
                    if mode is not None:
                        event["expected_mode"] = mode
                    self._event(event, current)
                else:
                    self.log("proposal_blocked", label=event["cls"], age_ms=self.clock()-received_ms)
            return
        block, self.filter_state = notch_iir(raw, hz, device["notch_hz"], device["notch_q"], self.filter_state)
        self.samples += len(block)
        stamp = (self.samples - 1) / hz
        self.front.push(block, stamp)
        times = tuple(self.front.times)
        values = ()
        if times:
            windows = np.asarray(self.front.windows)
            coarse, fine = features_batch(windows, 6), features_batch(windows, 12)
            self.history.extend(zip(times, coarse, fine))
            self.new_windows += len(times)
            onset = self.model.onset_pkg
            main, auxiliary = scores_onset(self.model.onset_model, coarse, onset["mean"].numpy(),
                                         onset["scale"].numpy())
            other = np.max(np.delete(auxiliary[:, 1:], self.onset_index - 1, axis=1), axis=1)
            values = np.column_stack((auxiliary[:, self.onset_index], main[:, self.main_index], other))
            if self.drag and self.drag.fast and current():
                for t, q, p in zip(times, auxiliary, main):
                    self.drag.observe(t, q[DETECTION_CLASSES.index("pinch")],
                                      p[self.model.cfg["classes"].index("pinch")])
        self.front.windows.clear()
        self.front.times.clear()
        self.pair.observe(raw, block, stamp, times, values)
        if len(self.history) >= 20 and self.new_windows >= 6:
            self.new_windows = 0
            stamps, coarse, fine = map(np.asarray, zip(*self.history))
            start = self.clock()
            events = self.model.events(coarse, fine, stamps, self.samples / hz)
            self.log("inference", sample_s=round(stamp,3), wait_ms=start-received_ms,
                     compute_ms=self.clock()-start)
            for event in events:
                if not current():
                    return
                if event["t"] > self.processed:
                    self._event(event, current)
            self.processed = round(float(stamps[-1]), 3)
        self.timer(current)

    def _event(self, event, current):
        label = event["cls"]
        if event.get("rule") in ("pinch_direct", "pinch_primary_release"):
            self.log(event["rule"], window_peak=event["window_peak"],
                     quiet_min=event.get("quiet_min"), mode=self._p01_mode())
        elif event.get("rule"):
            self.log("pinch_rescue", original=event["original"], window_peak=event["window_peak"],
                     click_score=event["click_score"], mode=self._p01_mode())
        self.log("gesture", label=label, anchor_s=event["t"], confidence=event.get("prob"))
        if label == "clutch_thumb_ring" and self.clutch:
            if self.drag:
                self.drag.release("freeze")
            self.frozen = not self.frozen
            if self.pair is not None:
                self.pair.cancel(self.clock())
            if self.combined:
                self.scrolling = False
            self.on_mode(self.frozen, self.scrolling)
            self.log("freeze", active=self.frozen)
        elif label == "pinch" and self.pinch and not self.frozen:
            if self.pair is not None:
                self.pair.cancel(self.clock())
            if self.combined:
                with self.drag.lock:
                    if event.get("expected_mode") is not None and (
                            self._p01_mode() != event["expected_mode"] or not current()
                            or not self._fresh(self.clock())):
                        self.log("pinch_mode_changed", expected=event["expected_mode"])
                        return
                    if self.drag.active:
                        # The down gesture was index, so this pinch cannot be its duplicate.
                        self.drag.release("pinch")
                    elif not self._blocked() and current() and self._fresh(self.clock()):
                        self._scroll(not self.scrolling)
            elif self.drag:
                self.drag.toggle(event["t"], lambda: current() and self._fresh(self.clock()))
            else:
                self._scroll(not self.scrolling)
        elif self._blocked():
            self.log("click_blocked", label=label)
        elif label == "middle_click" and self.right:
            if self.pair is not None:
                self.pair.cancel(self.clock())
            if self.combined and self.scrolling:
                self.log("click_blocked", label=label)
                return
            self._send(3, 1, 0, current)
        elif self.pair is None and label in ("index_click", "index_double_click"):
            from types import SimpleNamespace
            count = 2 if label == "index_double_click" else 1
            anchor = round(event["t"] * 1000)
            if self.combined and self.scrolling:
                self._scroll_intent(SimpleNamespace(count=count, episode=anchor, origin="p01"), current)
                return
            self.log("left_request", episode=anchor, count=count, origin="p01",
                     gap_ms=48, requested_ms=self.clock())
            self._send(1, count, 48, current, anchor_ms=anchor)
        elif label == "index_click" and not self.frozen and self._fresh(self.clock()):
            self.log("left_candidate", anchor_s=event["t"], host_ms=self.clock())
            if self.pair.offer_first(event["t"], self.clock()):
                self.log("absorbed_late_f1", anchor_s=event["t"], host_ms=self.clock())


class TrialWorker(GestureWorker):
    def current(self, generation):
        return super().current(generation) and self.enabled()

    enabled = staticmethod(lambda: True)

    def reset(self):
        super().reset()
        with self.ready:
            self.ready.notify_all()

    def run(self):
        applied = -1
        try:
            while True:
                with self.ready:
                    while not self.pending and not self.stopping and self.generation == applied:
                        deadline = self.live.pair.deadline if self.live.pair is not None else None
                        delay = None if deadline is None else max(0., (deadline - self.live.clock()) / 1000)
                        if not self.ready.wait(delay):
                            break
                    if self.stopping:
                        return
                    frame = self.pending.popleft() if self.pending else None
                    generation = self.generation
                    self.active_generation = generation
                    reset_modes = self.reset_modes
                    self.reset_modes = False
                if reset_modes:
                    self.live.frozen = self.live.scrolling = False
                if generation != applied:
                    self.live.reset("session_change" if reset_modes else "queue_overflow",
                                    generation=generation, queued=len(self.pending))
                    applied = generation
                def current():
                    return self.current(generation)

                if frame is None:
                    self.live.timer(current)
                else:
                    packet, received = frame
                    self.live.push(packet, current, round(received * 1000))
        except Exception as exc:
            self.error = exc
            self.on_failure()
        finally:
            if self.live.drag:
                self.live.drag.release("worker_exit")


def wheel_delta(axis, dx, dy):
    # X11 up increases volume. Rightward motion should increase it too.
    return {"vertical": dy, "horizontal": dx, "slider": -dx}[axis]


class TrialCursor(CursorOutput):
    def __init__(self, *args):
        self.dispatch_lock = RLock()
        self.drag = None
        self.enabled = lambda: True
        self.check_inference = lambda: None
        self.last_mode = None
        self.notify = lambda mode: None
        super().__init__(*args)

    def tick(self, now):
        with self.dispatch_lock:
            if self.drag:
                self.drag.check()
            self.check_inference()
            online = self.enabled()
            if online:
                super().tick(now)
            mode = ("WAIT" if not online else "FROZEN" if self.frozen else
                    "DRAG" if self.drag and self.drag.active else
                    "SCROLL" if self.scrolling else "MOVE")
            if mode != self.last_mode:
                self.last_mode = mode
                self.notify(mode)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pair-model", type=Path,
                        default=Path(__file__).resolve().parents[1] / "weights" / "spectral_svm_f1_shadow.npz")
    parser.add_argument("--check", action="store_true", help="校验权重与依赖，随后退出")
    parser.add_argument("--click", action="store_true", help="启用真实鼠标按钮输出")
    parser.add_argument("--cursor-dir", type=Path, default=Path.home() / "airmouse" / "cursor")
    parser.add_argument("--display", default=os.environ.get("DISPLAY", ":0"))
    parser.add_argument("--port", type=int, default=9001)
    parser.add_argument("--wheel", choices=["vertical","horizontal","slider"], default="vertical")
    parser.add_argument("--hud", action="store_true", help="显示桌面状态角标，需要 tkinter")
    parser.add_argument("--interval", type=float, default=1.0)
    parser.add_argument("--pinch-mode", choices=("scroll", "drag", "combined"), default="scroll")
    parser.add_argument("--drag-timeout", type=float, default=15., help="最长按住秒数")
    parser.add_argument("--fast-release", action="store_true", help="实验性启动检测提前释放")
    parser.add_argument("--short-cross", action="store_true",
                        help="组合版实验：跨类冷却 600ms，同类保持 1200ms")
    parser.add_argument("--p01", action="store_true", help="P01 TCN with direct double click")
    parser.add_argument("--fixed720", action="store_true", help="P01 fixed 720 ms fallback")
    parser.add_argument("--click-recall", action="store_true", help="P01 enhanced index clicks")
    parser.add_argument("--p01-stride", type=int, choices=(1, 2), default=2, help="P01 network step in 24 ms packets")
    global SESSION
    parser.add_argument("--record-live", type=Path, help="Create a private live recording directory")
    args = parser.parse_args()
    if args.click_recall:
        args.fixed720 = True
    if args.fixed720 and not args.p01:
        parser.error("--fixed720 requires --p01")
    if args.p01 and (args.fast_release or args.short_cross):
        parser.error("P01 cannot use F1 fast release or short cross")
    if args.short_cross and args.pinch_mode != "combined":
        parser.error("--short-cross requires combined mode")
    if not 1 <= args.drag_timeout <= 120:
        parser.error("--drag-timeout must be 1..120 seconds")
    if args.fast_release and args.pinch_mode == "scroll":
        parser.error("--fast-release requires drag or combined mode")
    if not np.isfinite(args.interval) or args.interval <= 0:
        parser.error("--interval must be positive and finite")
    if args.click and not args.check and shutil.which("xdotool") is None:
        parser.error("xdotool is required for native clicks")
    torch.set_num_threads(1)
    if args.p01:
        from p01_tcn import P01
        model, pair = P01(args.fixed720, recall=args.click_recall, stride=args.p01_stride), None
        cooldown = dict(pinch_direct=args.click_recall and args.pinch_mode == "combined",
                        pinch_guard=args.click_recall and args.pinch_mode == "combined",
                        stride_ms=24*args.p01_stride, catch_up_ms=24, profile="p01-recall" if args.click_recall else "p01", min_ms=720 if args.fixed720 else 288,
                        background_frames=0 if args.fixed720 else 3,
                        interval_ms=round(args.interval * 1000))
    else:
        pair = BufferedLeftClick(SpectralPairModel(args.pair_model))
        model = ReplayModel("f1")
        from decoder_trace import install
        if args.short_cross:
            model.setup = dict(model.setup, cross=.6)
        model.reset_trace = install(model, trace)
        cooldown = dict(cross_s=model.setup["cross"], same_s=model.setup["same"])
    if args.check:
        trace("check_ok", emg_hz=model.cfg["device"]["emg_hz"], ticks=pair.model.ticks if pair else [],
              pair_cap_ms=pair.model.cap_ms if pair else 0, pinch_mode=args.pinch_mode, fast_release=args.fast_release,
              **cooldown)
        return
    sys.path.insert(0, str(args.cursor_dir))
    from cursor_v3 import CalibV3, MapperV3, make_sink

    calib = CalibV3.load(args.cursor_dir / "calib_v3.json")
    os.environ["DISPLAY"] = args.display
    sink = make_sink("xtest", args.display)

    class TrialMapper(MapperV3):
        def step(self, *values):
            dx, dy, a, b = super().step(*values)
            if cursor.scrolling:
                dy = wheel_delta(args.wheel, dx, dy)
            return dx, dy, a, b

        def _dz(self, value):
            return smooth_deadzone(value, self.dz, 2.)

    def make_mapper():
        return TrialMapper(calib, kx=30., ky=16., deadzone=2.)

    stopping = Event()

    def stop_source():
        stopping.set()
        source.stop()

    button_event = sink.xtst.XTestFakeButtonEvent
    button_event.argtypes = [c_void_p, c_uint, c_int, c_ulong]

    def wheel(direction):
        button = (7 if direction > 0 else 6) if args.wheel == "horizontal" else (5 if direction > 0 else 4)
        trace("wheel", button=button, native=args.click, axis=args.wheel)
        if args.click and not stopping.is_set():
            button_event(sink.dp, button, 1, 0)
            button_event(sink.dp, button, 0, 0)
            sink.x11.XFlush(sink.dp)

    cursor = TrialCursor(make_mapper, sink, wheel, model.cfg["device"]["imu_hz"], 100., 80., stop_source)

    hud = None
    if args.hud:
        hud = subprocess.Popen([sys.executable, str(Path(__file__).with_name("status_hud.py"))],
                               stdin=subprocess.PIPE, text=True)
    def notify(mode):
        nonlocal hud
        trace("mode", state=mode, axis=args.wheel)
        if hud is not None:
            try:
                hud.stdin.write(mode+"\n")
                hud.stdin.flush()
            except OSError:
                trace("hud_unavailable")
                hud = None
    cursor.notify = notify

    def left_button(down):
        if down and stopping.is_set():
            raise RuntimeError("shutdown during drag start")
        if not args.click:
            return
        if button_event(sink.dp, 1, int(down), 0):
            sink.x11.XFlush(sink.dp)
        elif down:
            trace("dispatch_failed", action="drag_down")
            raise RuntimeError("XTest left down failed")
        else:
            subprocess.run(["xdotool", "mouseup", "1"], check=True, timeout=1)

    if args.pinch_mode in ("drag", "combined"):
        cursor.drag = DragSwitch(cursor.dispatch_lock, left_button, monotonic_ms, trace,
                                 round(1000 * args.drag_timeout), args.fast_release)

    def dispatch(button, count, gap, allowed):
        with cursor.dispatch_lock:
            if stopping.is_set() or not allowed():
                return False
            trace("click_dispatch", button=button, count=count, requested_gap_ms=gap,
                  native=args.click, host_ms=monotonic_ms())
            if args.click:
                command = ["xdotool", "click"]
                if count == 2:
                    command.extend(("--repeat", "2", "--delay", str(gap)))
                command.append(str(button))
                if stopping.is_set():
                    return False
                try:
                    subprocess.run(command, check=True, timeout=2)
                except (OSError, subprocess.CalledProcessError, subprocess.TimeoutExpired) as exc:
                    trace("dispatch_failed", button=button, count=count, error=str(exc))
                    try:
                        subprocess.run(["xdotool", "mouseup", str(button)], check=False, timeout=.5)
                    except (OSError, subprocess.TimeoutExpired):
                        trace("mouse_release_failed", button=button)
                    raise
        if args.click:
            trace("click_command_returned", button=button, count=count, host_ms=monotonic_ms())
        return True

    live = TrialLive(model, pair, dispatch, args.interval, (True, True, True),
                     drag=cursor.drag, combined=args.pinch_mode == "combined")
    gestures = TrialWorker(live, stop_source, cursor.mode)
    live.on_mode = gestures.change_mode
    cursor.check_inference = live.check_inference

    def invalidate():
        gestures.reset()
        if cursor.drag:
            cursor.drag.disconnect()
        cursor.reset()

    guard = StreamGuard(invalidate)
    cursor.enabled = lambda: not stopping.is_set() and guard.check()
    gestures.enabled = lambda: not stopping.is_set() and guard.fresh()

    def reset():
        guard.clear()
        invalidate()

    def on_frame(frame):
        if SESSION is not None and frame.kind in (TYPE_EMG, TYPE_IMU):
            SESSION.frame(frame)
        if stopping.is_set() or not guard.check(frame):
            return
        if cursor.drag and frame.kind in (TYPE_EMG, TYPE_IMU) and frame.count:
            cursor.drag.packet(frame.kind == TYPE_IMU, frame.ts_ms)
        if frame.kind == TYPE_EMG:
            gestures.push(frame)
        elif frame.kind == TYPE_IMU:
            cursor.push(frame)

    def status(message):
        if message.startswith("[tcp] disconnected"):
            reset()
        trace("stream", message=message)

    source = TcpSource("127.0.0.1", args.port, on_frame, on_status=status, on_connect=reset)
    if args.record_live:
        import atexit
        from live_session import Session
        SESSION = Session(args.record_live)
        atexit.register(SESSION.close)
        trace("recording", directory=str(SESSION.path), classes=model.cfg["classes"])
    trace("trial_started", wheel=args.wheel, native=args.click, port=args.port, decision_cap_ms=pair.model.cap_ms if pair else 0,
          pinch_mode=args.pinch_mode, fast_release=args.fast_release, pid=os.getpid(), **cooldown)
    # Let the receive loop unwind normally, including the release path.
    for sig in (signal.SIGTERM, getattr(signal, "SIGHUP", None)):
        if sig is not None:
            signal.signal(sig, lambda *_: stop_source())
    cursor.start()
    gestures.start()
    try:
        source.run()
    except KeyboardInterrupt:
        pass
    finally:
        stop_source()
        try:
            if cursor.drag:
                cursor.drag.release("shutdown")
        finally:
            gestures.close()
            cursor.close()
            if hud is not None:
                hud.stdin.close()
            if cursor.drag:
                cursor.drag.release("shutdown")
    if SESSION is not None:
        SESSION.close()
    for worker in (gestures, cursor):
        if worker.error is not None:
            raise worker.error


if __name__ == "__main__":
    main()
