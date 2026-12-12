"""Headless trial checks. Never connect to an X server."""
from pathlib import Path
import sys
from threading import RLock
import unittest
from types import SimpleNamespace
import socket
import struct
from threading import Event

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "infer"))
from f1_double_click_trial import (BufferedLeftClick, DragSwitch, ReplayModel,
                                   SpectralPairModel, TrialLive, torch)
from f1_double_click_trial import StreamGuard, TYPE_EMG, TYPE_IMU, TcpSource


class PinchTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.model = ReplayModel("f1")
        cls.svm = SpectralPairModel(ROOT / "weights/spectral_svm_f1_shadow.npz")

    def setUp(self):
        self.now, self.calls, self.events = 1000, [], []
        self.drag = DragSwitch(RLock(), self.calls.append, lambda: self.now, self.log)
        self.live = TrialLive(self.model, BufferedLeftClick(self.svm), self.dispatch, 1,
                              (True, True, True), lambda: self.now, self.log, self.drag)
        self.feed()

    def log(self, event, **kw):
        self.events.append((event, kw.get("reason")))

    def dispatch(self, button, count, gap, allowed):
        self.assertTrue(allowed())
        self.calls.append((button, count, gap))
        return True

    def feed(self):
        self.live.last_packet_ms = self.now
        for imu in (False, True):
            self.drag.packet(imu, self.now)

    def advance(self, steps):
        for _ in range(steps):
            self.now += 100
            self.feed()

    def event(self, name="pinch"):
        self.live._event(dict(cls=name, t=self.now / 1000), lambda: True)

    def settle(self, double=False):
        pair = self.live.pair
        if double:
            self.assertTrue(pair.arbiter.confirm_double(pair.pending.episode, "f1", self.now))
        else:
            self.assertTrue(pair.arbiter.confirm_single(pair.pending.episode, self.now))
        self.live.timer(lambda: True)

    def test_combined_scroll_drag_release_then_double(self):
        self.live.combined = True
        modes = []
        self.live.on_mode = lambda f, s: modes.append((f, s))
        self.event()
        self.assertTrue(self.live.scrolling)
        self.advance(20)
        self.event("index_click")
        self.assertFalse(self.calls)
        self.settle()
        self.assertEqual(self.calls, [True])
        self.assertEqual(modes, [(False, True), (False, False)])
        self.advance(20)
        self.event()
        self.assertFalse(self.live.scrolling)
        self.advance(20)
        self.event("index_click")
        self.settle(double=True)
        self.assertEqual(self.calls, [True, False, (1, 2, 48)])

    def test_combined_scroll_ignores_double_and_right(self):
        self.live.combined = True
        self.event()
        self.advance(20)
        self.event("index_click")
        self.settle(double=True)
        self.event("middle_click")
        self.assertTrue(self.live.scrolling)
        self.event()
        self.assertFalse(self.live.scrolling)
        self.assertFalse(self.calls)

    def test_timeout_in_scroll_cannot_start_drag(self):
        self.live.combined = True
        self.event()
        self.advance(20)
        self.event("index_click")
        self.advance(4)
        self.live.timer(lambda: True)
        self.assertTrue(self.live.scrolling)
        self.assertFalse(self.calls)
        self.assertIn(("scroll_unconfirmed_ignored", None), self.events)

    def test_late_double_cannot_start_drag(self):
        self.live.combined = True
        self.event()
        self.advance(20)
        self.event("index_click")
        pair = self.live.pair
        self.now = pair.deadline + 1
        self.live.last_packet_ms = self.now
        self.drag.last_emg = self.drag.last_imu = self.now
        self.assertFalse(pair.arbiter.confirm_double(pair.pending.episode, "f1", self.now))
        self.live.timer(lambda: True)
        self.assertTrue(self.live.scrolling)
        self.assertFalse(self.calls)

    def test_standalone_scroll_reset(self):
        self.live.drag = None
        self.event()
        self.live.reset()
        self.assertFalse(self.live.scrolling)

    def test_real_decoder_cross_only(self):
        import numpy as np
        from replay import decode
        classes = self.model.cfg["classes"]
        trace = SimpleNamespace(t=np.array([1., 1.8, 2.6]), prob=np.ones(3))
        entry = dict(q=np.zeros((3, 5)), recovery=np.zeros(3),
                     models=np.zeros((4, 3, len(classes))))
        def accepted(labels, cross):
            steps = ((range(3), range(3), [classes.index(k) for k in labels]), ())
            return [e["cls"] for e in decode.decisions(
                trace, steps, entry, dict(self.model.setup, cross=cross), classes)]
        seq = ["pinch", "index_click", "pinch"]
        self.assertEqual(accepted(seq, 1.2), ["pinch", "pinch"])
        self.assertEqual(accepted(seq, .6), seq)
        self.assertEqual(accepted(["pinch"] * 3, .6), ["pinch", "pinch"])

    def test_guard_expires_either_stream_and_requires_recovery(self):
        for missing in (TYPE_EMG, TYPE_IMU):
            resets = []
            g = StreamGuard(lambda: resets.append(True), lambda: self.now)
            def packet(kind):
                return g.check(SimpleNamespace(kind=kind, ts_ms=self.now, count=12))
            self.assertFalse(packet(TYPE_EMG))
            self.assertTrue(packet(TYPE_IMU))
            other = TYPE_EMG if missing == TYPE_IMU else TYPE_IMU
            for _ in range(12):
                self.now += 30
                packet(other)
                g.check()
            self.assertFalse(g.ready)
            self.assertEqual(resets, [True])
            self.assertTrue(packet(missing))

    def test_tcp_stop_stops_dispatch_in_same_batch(self):
        listening = Event()
        frames = []
        def receive(frame):
            frames.append(frame)
            source.stop()
        source = TcpSource("127.0.0.1", 0, receive, on_status=lambda _: listening.set())
        source.start()
        try:
            self.assertTrue(listening.wait(2))
            payload = struct.pack("<2sBBBBHQB", b"RK", 1, TYPE_EMG, 0, 0, 225, 240, 12)
            with socket.create_connection(source.srv.getsockname(), timeout=2) as peer:
                peer.sendall((payload + bytes(216)) * 2)
                source.join(2)
                self.assertFalse(source.is_alive())
                self.assertEqual(len(frames), 1)
        finally:
            source.stop()

    def test_repeated_packet_cannot_rearm_after_loss(self):
        g = StreamGuard(lambda: None, lambda: self.now)
        imu = SimpleNamespace(kind=TYPE_IMU, ts_ms=123, count=18)
        g.check(imu)
        for i in range(30):
            self.now += 24
            g.check(SimpleNamespace(kind=TYPE_EMG, ts_ms=self.now, count=12))
            g.check(imu)
            if i >= 13:
                self.assertFalse(g.ready)

    def test_heartbeat_neither_arms_nor_interrupts(self):
        from rk_protocol import TYPE_HEARTBEAT
        g = StreamGuard(lambda: None, lambda: self.now)
        heartbeat = SimpleNamespace(kind=TYPE_HEARTBEAT, ts_ms=0, count=0)
        g.check(SimpleNamespace(kind=TYPE_EMG, ts_ms=1, count=12))
        self.assertFalse(g.check(heartbeat))
        self.assertFalse(g.fresh())
        self.assertTrue(g.check(SimpleNamespace(kind=TYPE_IMU, ts_ms=1, count=18)))
        self.assertFalse(g.check(heartbeat))
        self.assertTrue(g.fresh())

    def test_combined_pinch_after_index_is_not_a_duplicate(self):
        self.live.combined = True
        self.event()
        self.advance(20)
        self.event("index_click")
        self.settle()
        self.advance(3)
        self.event()
        self.assertEqual(self.calls, [True, False])
        self.assertFalse(self.live.scrolling)

    def test_combined_exit_cancels_pending_switch(self):
        self.live.combined = True
        self.event()
        self.event("index_click")
        self.event()
        self.advance(5)
        self.live.timer(lambda: True)
        self.assertFalse(self.calls)
        self.assertFalse(self.live.scrolling)

    def test_combined_freeze_and_reset_exit_scroll(self):
        self.live.combined = True
        self.event()
        self.event("clutch_thumb_ring")
        self.event("clutch_thumb_ring")
        self.assertFalse(self.live.scrolling)
        self.event()
        self.live.reset()
        self.assertFalse(self.live.scrolling)
        self.assertFalse(self.calls)

    def test_combined_early_release_does_not_reenter_scroll(self):
        self.live.combined = True
        self.event()
        self.advance(20)
        self.event("index_click")
        self.settle()
        self.drag.release("new_onset")
        self.advance(5)
        self.event()
        self.assertFalse(self.live.scrolling)
        self.assertEqual(self.calls, [True, False])

    def test_click_interlock_and_release(self):
        self.event("index_click")
        self.assertIsNotNone(self.live.pair.pending)
        self.event()
        self.assertIsNone(self.live.pair.pending)
        self.advance(20)
        self.event("index_click")
        self.event("middle_click")
        self.assertIsNone(self.live.pair.pending)
        self.assertEqual(self.calls, [True])
        self.event()
        self.advance(15)
        self.event("middle_click")
        self.assertEqual(self.calls, [True, False, (3, 1, 0)])
        self.assertFalse(self.live.scrolling)

    def test_scroll_version(self):
        self.live.drag = None
        self.event()
        self.assertTrue(self.live.scrolling)
        self.event()
        self.assertFalse(self.live.scrolling)
        self.assertFalse(self.calls)

    def test_freeze(self):
        self.event()
        self.event("clutch_thumb_ring")
        self.event()
        self.assertEqual(self.calls, [True, False])
        self.assertTrue(self.live.frozen)

    def test_stream_loss_without_new_packets(self):
        self.event()
        self.now += 301
        self.drag.check()
        self.drag.disconnect()
        self.assertEqual(self.calls, [True, False])
        self.assertIn(("drag_up", "stream_silent"), self.events)

    def test_imu_repeat(self):
        self.event()
        for _ in range(4):
            self.now += 100
            self.drag.packet(True, 1000)
            self.drag.packet(False, self.now)
        self.assertEqual(self.calls, [True, False])

    def test_imu_jump(self):
        self.event()
        self.drag.packet(True, 500)
        self.assertEqual(self.calls, [True, False])

    def test_imu_gap_before_down(self):
        self.drag.packet(True, 500)
        self.event()
        self.assertFalse(self.calls)

    def test_duplicate_does_not_release(self):
        self.event()
        self.advance(1)
        self.event()
        self.assertEqual(self.calls, [True])
        self.drag.release("shutdown")

    def test_timeout(self):
        self.event()
        self.advance(150)
        self.assertEqual(self.calls, [True, False])
        self.assertIn(("drag_up", "timeout"), self.events)

    def test_reset_and_disconnect(self):
        self.event()
        self.live.reset()
        self.advance(16)
        self.event()
        self.drag.disconnect()
        self.event()
        self.assertEqual(self.calls, [True, False, True, False])

    def test_stale_candidate(self):
        self.now += 150
        self.event()
        self.assertFalse(self.calls)

    def test_early_release_needs_quiet_and_new_pinch(self):
        self.drag.fast = True
        self.event()
        self.advance(6)
        for i in range(14):
            self.drag.observe(1.04 + .04*i, .9, .9)
        self.assertEqual(self.calls, [True])
        for t in (1.60, 1.64, 1.68):
            self.drag.observe(t, .1, .05)
        self.drag.observe(1.72, .95, .9)
        self.assertTrue(self.drag.active)
        self.drag.observe(1.76, .9, .9)
        self.event("middle_click")
        self.event("index_click")
        self.assertIsNone(self.live.pair.pending)
        self.advance(6)
        self.event()  # late F1 for the same release
        self.assertEqual(self.calls, [True, False])
        self.assertIn(("drag_up", "new_onset"), self.events)

    def test_failed_down_also_releases(self):
        def fail(down):
            self.calls.append(down)
            if down:
                raise RuntimeError("output error")
        self.drag.emit = fail
        with self.assertRaises(RuntimeError):
            self.event()
        self.assertEqual(self.calls, [True, False])

    def test_failure_retries_up_at_exit(self):
        self.event()
        self.drag.emit = lambda _: self.fail("up failed")
        with self.assertRaises(AssertionError):
            self.drag.release("timeout")
        self.drag.emit = self.calls.append
        self.drag.release("shutdown")
        self.assertEqual(self.calls, [True, False])
