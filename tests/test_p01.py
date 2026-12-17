import sys
import unittest
from pathlib import Path
from threading import RLock

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "infer"))
from f1_double_click_trial import TrialLive, DragSwitch
from p01_tcn import P01, Rearm


class TestP01(unittest.TestCase):
    def test_rearm(self):
        r = Rearm()
        click, bg = np.eye(6)[1], np.eye(6)[0]
        self.assertEqual([r.step(click) for _ in range(3)], [None,None,1])
        for x in [bg]*3 + [click]*8:
            self.assertIsNone(r.step(x))
        self.assertEqual(r.step(click), 1)
        for x in [click]*60 + [bg]*2 + [click]*20:
            self.assertIsNone(r.step(x))

    def test_recall(self):
        from p01_tcn import ClickRecall
        r = ClickRecall()
        bg = np.eye(6)[0]
        weak = np.array([.2,.8,0,0,0,0])
        self.assertIsNone(r.step_pair(bg, weak))
        self.assertEqual(r.step_pair(bg, weak)[0], 1)
        for _ in range(29):
            self.assertIsNone(r.step_pair(weak, bg))
        self.assertEqual(r.step_pair(weak, bg)[0], 1)
        net = P01(recall=True)
        for i in range(55):
            self.assertIsNone(net.push(np.zeros((12,9)), i*.024))
        net.reset()
        self.assertIsNone(net.quiet.value)

    def test_fixed(self):
        r = Rearm(fixed720=True)
        click, bg = np.eye(6)[1], np.eye(6)[0]
        seq = [click]*3 + [bg]*3 + [click]*57
        self.assertEqual([i for i,p in enumerate(seq) if r.step(p)], [2,32,62])

    def test_dispatch(self):
        actions = []
        def send(b,n,g,ok):
            if ok():
                actions.append((b,n,g))
                return True
        def log(*args, **kw):
            pass
        drag = DragSwitch(RLock(), actions.append, lambda: 1000, log)
        net = P01()
        self.assertEqual(net.cfg['device']['imu_hz'], 200)
        live = TrialLive(net,None,send,.25,(True,True,True),lambda:1000,log,drag,True)
        live.last_packet_ms = 1000
        for imu in [False, True]:
            drag.packet(imu,1000)
        def event(c,t):
            live._event(dict(cls=c,t=t), lambda:True)
        event('index_double_click',2)
        event('index_click',2.1)
        event('index_click',2.288)
        event('middle_click',3)
        event('pinch',4)
        self.assertTrue(live.scrolling)
        event('index_double_click',5)
        self.assertFalse(drag.active)
        event('index_click',6)
        self.assertTrue(drag.active)
        live.reset('disconnect')
        self.assertEqual(actions,[(1,2,48),(1,1,48),(3,1,0),True,False])
