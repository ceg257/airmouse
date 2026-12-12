"""Headless trial checks. Never connect to an X server."""
from pathlib import Path
import sys
from threading import RLock
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "infer"))
from f1_double_click_trial import (BufferedLeftClick, DragSwitch, ReplayModel,
                                   SpectralPairModel, TrialLive, torch)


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
