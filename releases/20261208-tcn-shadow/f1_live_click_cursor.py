"""Continuous f1 mouse demo with paced IMU output. Place beside replay.py."""
import argparse
from collections import deque
from ctypes import c_int, c_uint, c_ulong, c_void_p
from pathlib import Path
import math
import os
import subprocess
import sys
from threading import Condition, Event, Lock, Thread
import time

import numpy as np
import torch

from replay import CaptureFeatures, ReplayModel
from common import features_batch, notch_iir


class LiveClick:
    def __init__(self, model, interval, send_click, clutch=False, right_click=None, pinch_scroll=False):
        self.model = model
        self.interval = interval
        self.actions = {"index_click": (send_click, "左击")}
        if right_click is not None:
            self.actions["middle_click"] = (right_click, "右击")
        self.clutch = clutch
        self.pinch_scroll = pinch_scroll
        self.scrolling = False
        self.frozen = False
        self.on_mode = lambda frozen, scrolling: None
        self.last_sent = dict.fromkeys(self.actions, -math.inf)
        self.reset()

    def reset(self):
        self.front = CaptureFeatures(self.model.cfg)
        self.history = deque(maxlen=150)
        self.filter_state = None
        self.samples = 0
        self.new_windows = 0
        self.processed = -math.inf
        self.last_click_event = dict.fromkeys(self.actions, -math.inf)
        self.last_stamp = None

    def push(self, frame, current=lambda: True):
        device = self.model.cfg["device"]
        hz = device["emg_hz"]
        if self.last_stamp is not None and not 0 < frame.ts_ms - self.last_stamp <= device["gap_ms"]:
            self.reset()
        self.last_stamp = frame.ts_ms
        block, self.filter_state = notch_iir(frame.data.T, hz, device["notch_hz"],
                                              device["notch_q"], self.filter_state)
        self.samples += len(block)
        self.front.push(block, (self.samples - 1) / hz)
        for window, stamp in zip(self.front.windows, self.front.times):
            self.history.append((stamp, features_batch(window[None], 6)[0],
                                 features_batch(window[None], 12)[0]))
            self.new_windows += 1
        self.front.windows.clear()
        self.front.times.clear()
        if len(self.history) < 20 or self.new_windows < 6:
            return
        self.new_windows = 0
        stamps, coarse, fine = map(np.asarray, zip(*self.history))
        events = self.model.events(coarse, fine, stamps, self.samples / hz)
        for event in events:
            if not current():
                return
            stamp = event["t"]
            if stamp <= self.processed:
                continue
            if self.clutch and event["cls"] == "clutch_thumb_ring":
                self.frozen = not self.frozen
                self.on_mode(self.frozen, self.scrolling)
                state = "已冻结" if self.frozen else "已恢复"
                print(f"{stamp:.3f}s 无名指离合：光标{state}", flush=True)
                continue
            label = event["cls"]
            if label == "pinch" and self.pinch_scroll and not self.frozen:
                self.scrolling = not self.scrolling
                self.on_mode(self.frozen, self.scrolling)
                state = "开启" if self.scrolling else "关闭"
                print(f"{stamp:.3f}s pinch：滚轮模式{state}", flush=True)
                continue
            if label not in self.actions or self.frozen:
                continue
            if (stamp - self.last_click_event[label] < self.interval or
                    time.monotonic() - self.last_sent[label] < self.interval):
                print(f"{stamp:.3f}s {label}：保护间隔内，已跳过", flush=True)
                continue
            send, name = self.actions[label]
            send()
            self.last_sent[label] = time.monotonic()
            self.last_click_event[label] = stamp
            print(f"{stamp:.3f}s {label}：已发送一次{name}", flush=True)
        self.processed = round(float(stamps[-1]), 3)


class GestureWorker(Thread):
    """Keep EMG inference and click commands off the TCP receive thread."""

    def __init__(self, live, on_failure, on_mode):
        super().__init__(daemon=True, name="emg-gestures")
        self.live = live
        self.on_failure = on_failure
        self.on_mode = on_mode
        self.ready = Condition()
        self.pending = deque()
        self.generation = 0
        self.reset_modes = True
        self.active_generation = -1
        self.stopping = False
        self.error = None

    def reset(self):
        with self.ready:
            self.pending.clear()
            self.generation += 1
            self.reset_modes = True

    def push(self, frame):
        with self.ready:
            if self.stopping:
                return
            if len(self.pending) >= 12:
                self.pending.clear()
                self.generation += 1
            self.pending.append((frame, time.monotonic()))
            self.ready.notify()

    def current(self, generation):
        with self.ready:
            return not self.stopping and generation == self.generation

    def change_mode(self, frozen, scrolling):
        with self.ready:
            if not self.stopping and self.active_generation == self.generation:
                self.on_mode(frozen, scrolling)

    def close(self):
        with self.ready:
            self.stopping = True
            self.pending.clear()
            self.ready.notify_all()
        self.join(timeout=1.0)

    def run(self):
        applied_generation = -1
        try:
            while True:
                with self.ready:
                    self.ready.wait_for(lambda: self.pending or self.stopping)
                    if self.stopping:
                        return
                    frame, received = self.pending.popleft()
                    generation = self.generation
                    self.active_generation = generation
                    reset_modes = self.reset_modes
                    self.reset_modes = False
                if reset_modes:
                    self.live.frozen = self.live.scrolling = False
                if generation != applied_generation:
                    self.live.reset()
                    applied_generation = generation
                if time.monotonic() - received > .24:
                    self.live.reset()
                    continue
                self.live.push(frame, lambda: self.current(generation))
        except Exception as exc:
            self.error = exc
            self.on_failure()


def smooth_deadzone(value, threshold, width):
    excess = max(0., abs(value) - threshold)
    if width:
        fraction = min(1., excess / width)
        excess *= fraction * fraction * (3. - 2. * fraction)
    return math.copysign(excess, value)


class CursorOutput(Thread):
    """Map samples on reception and send fractional motion at a fixed rate."""

    def __init__(self, make_mapper, sink, wheel, imu_hz, output_hz, pixels_per_notch, on_failure):
        super().__init__(daemon=True, name="imu-cursor")
        self.make_mapper = make_mapper
        self.sink, self.wheel = sink, wheel
        self.pixels_per_notch = pixels_per_notch
        self.sample_dt = 1. / imu_hz
        self.period = 1. / output_hz
        self.on_failure = on_failure
        self.lock = Lock()
        self.stopping = Event()
        self.error = None
        self.reset()

    def _clear_motion(self):
        self.mapper = None
        self.last_stamp = self.last_imu = None
        self.reset_fraction = True
        self.dx = self.dy = self.remaining = self.scroll_remainder = 0.

    def reset(self):
        with self.lock:
            self.frozen = self.scrolling = False
            self._clear_motion()

    def mode(self, frozen, scrolling):
        with self.lock:
            if (self.frozen, self.scrolling) != (frozen, scrolling):
                self.frozen, self.scrolling = frozen, scrolling
                self._clear_motion()

    def push(self, frame, received=None):
        now = time.monotonic() if received is None else received
        data = frame.data[:, :frame.count].T
        if not len(data):
            return
        with self.lock:
            if self.frozen:
                return
            if self.last_stamp is not None:
                elapsed = frame.ts_ms - self.last_stamp
                silent = now - self.last_imu > .24
                if elapsed == 0 and not silent:
                    return
                if not 0 < elapsed <= 240 or silent:
                    self._clear_motion()
            if self.mapper is None:
                self.mapper = self.make_mapper()
            self.last_stamp, self.last_imu = frame.ts_ms, now
            dx = dy = 0.
            for sample in data:
                x, y, _, _ = self.mapper.step(sample[:3], sample[3:], self.sample_dt)
                dx += x
                dy += y
            if self.scrolling:
                limit = 4. * self.pixels_per_notch
                self.scroll_remainder = min(limit, max(-limit, self.scroll_remainder + dy))
            elif dx or dy:
                self.dx += dx
                self.dy += dy
                self.remaining = min(.12, self.remaining + len(data) * self.sample_dt)

    def tick(self, now):
        with self.lock:
            if self.last_imu is not None and now - self.last_imu > .24:
                self._clear_motion()
            if self.reset_fraction:
                self.sink.acc[:] = [0., 0.]
                self.reset_fraction = False
            if self.frozen:
                return
            if self.scrolling:
                if abs(self.scroll_remainder) >= self.pixels_per_notch:
                    direction = 1 if self.scroll_remainder > 0 else -1
                    self.scroll_remainder -= direction * self.pixels_per_notch
                    self.wheel(direction)
                return
            if self.dx or self.dy:
                share = min(1., self.period / self.remaining) if self.remaining > 0 else 1.
                dx, dy = self.dx * share, self.dy * share
                self.dx -= dx
                self.dy -= dy
                self.remaining = max(0., self.remaining - self.period)
                self.sink.move(dx, dy)
            else:
                self.remaining = 0.

    def close(self):
        self.stopping.set()
        self.join(timeout=1.0)

    def run(self):
        next_tick = time.monotonic()
        try:
            while not self.stopping.is_set():
                self.tick(time.monotonic())
                next_tick += self.period
                wait = next_tick - time.monotonic()
                if wait > 0:
                    self.stopping.wait(wait)
                else:
                    next_tick = time.monotonic()
        except Exception as exc:
            self.error = exc
            self.on_failure()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--interval", type=float, default=1.0)
    parser.add_argument("--cursor", action="store_true", help="用手表 IMU 移动板卡桌面光标")
    parser.add_argument("--pinch-scroll", action="store_true", help="捏合切换腕部上下滚动")
    parser.add_argument("--right-click", "--right-toggle", action="store_true", help="中指触发一次完整右击")
    parser.add_argument("--clutch", action="store_true", help="用无名指离合冻结或恢复移动和左击")
    parser.add_argument("--cursor-kx", type=float, default=30., help="水平位移增益")
    parser.add_argument("--cursor-ky", type=float, default=16., help="垂直位移增益")
    parser.add_argument("--cursor-dz", type=float, default=2., help="角速度死区，单位 °/s")
    parser.add_argument("--cursor-dz-ramp", type=float, default=2., help="死区外的渐入宽度，单位 °/s")
    parser.add_argument("--cursor-output-hz", type=float, default=100., help="桌面输出节拍")
    args = parser.parse_args()
    if args.clutch and not args.cursor:
        parser.error("--clutch requires --cursor")
    if args.pinch_scroll and not args.cursor:
        parser.error("--pinch-scroll requires --cursor")
    if not math.isfinite(args.interval) or args.interval <= 0:
        parser.error("--interval must be positive and finite")
    if any(not math.isfinite(v) or v <= 0 for v in (args.cursor_kx, args.cursor_ky, args.cursor_output_hz)):
        parser.error("cursor gains and output rate must be positive and finite")
    if any(not math.isfinite(v) or v < 0 for v in (args.cursor_dz, args.cursor_dz_ramp)):
        parser.error("cursor deadzone values must be nonnegative and finite")
    repo_infer = Path(__file__).resolve().parents[2] / "infer"
    board_protocol = Path.home() / "airmouse" / "deploy" / "20261205" / "code"
    sys.path.extend(str(path) for path in (repo_infer, board_protocol) if (path / "rk_protocol.py").is_file())
    from rk_protocol import TYPE_EMG, TYPE_IMU, TcpSource

    def click(button):
        subprocess.run(["xdotool", "click", button], env=dict(os.environ, DISPLAY=":0"), check=True)

    torch.set_num_threads(1)
    live = LiveClick(ReplayModel("f1"), args.interval, lambda: click("1"), args.clutch,
                     (lambda: click("3")) if args.right_click else None, args.pinch_scroll)
    cursor = gestures = None

    def stop_source():
        source.stop()

    if args.cursor:
        cursor_dir = Path.home() / "airmouse" / "cursor"
        sys.path.insert(0, str(cursor_dir))
        from cursor_v3 import CalibV3, MapperV3, make_sink

        calib = CalibV3.load(cursor_dir / "calib_v3.json")
        os.environ["DISPLAY"] = ":0"
        sink = make_sink("xtest", ":0")

        class ResponsiveMapper(MapperV3):
            def _dz(self, value):
                return smooth_deadzone(value, self.dz, args.cursor_dz_ramp)

        def make_mapper():
            return ResponsiveMapper(calib, kx=args.cursor_kx, ky=args.cursor_ky, deadzone=args.cursor_dz)

        button_event = sink.xtst.XTestFakeButtonEvent
        button_event.argtypes = [c_void_p, c_uint, c_int, c_ulong]

        def wheel(direction):
            button = 5 if direction > 0 else 4
            button_event(sink.dp, button, 1, 0)
            button_event(sink.dp, button, 0, 0)
            sink.x11.XFlush(sink.dp)

        cursor = CursorOutput(make_mapper, sink, wheel, live.model.cfg["device"]["imu_hz"],
                              args.cursor_output_hz, 60. * args.cursor_ky / 12., stop_source)
        gestures = GestureWorker(live, stop_source, cursor.mode)
        live.on_mode = gestures.change_mode

    def connected():
        if cursor is not None:
            gestures.reset()
            cursor.reset()
            print("已连接：腕部移动光标，食指单击。", flush=True)
        else:
            live.reset()
            live.frozen = live.scrolling = False

    def on_frame(frame):
        if frame.kind == TYPE_EMG:
            if gestures is None:
                live.push(frame)
            else:
                gestures.push(frame)
        elif frame.kind == TYPE_IMU and cursor is not None:
            cursor.push(frame)

    def status(message):
        if cursor is not None and message.startswith("[tcp] disconnected"):
            gestures.reset()
            cursor.reset()
        print(message, flush=True)

    source = TcpSource("127.0.0.1", 9001, on_frame, on_status=status, on_connect=connected)
    if args.right_click:
        print("中指单击：已启用一次完整右击。", flush=True)
    if args.pinch_scroll:
        print("捏合切换滚轮已启用，初始为光标模式。", flush=True)
    print(f"持续识别 f1，左击保护间隔 {args.interval:g} 秒，Ctrl+C 结束。", flush=True)
    if cursor is not None:
        cursor.start()
        gestures.start()
    try:
        source.run()
    except KeyboardInterrupt:
        pass
    finally:
        source.stop()
        if cursor is not None:
            gestures.close()
            cursor.close()
    if cursor is not None:
        for worker in (gestures, cursor):
            if worker.error is not None:
                raise worker.error


if __name__ == "__main__":
    main()
