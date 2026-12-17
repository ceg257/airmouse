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

    def test_stride_catchup_expiry_and_cooldown(self):
        net = P01(recall=True, stride=2)
        net._predict = lambda ref: np.eye(6)[[1,1]]
        raw = np.zeros((12,9))
        def step(i, **kw):
            return net.push(raw+i, i*.024, **kw)
        for i in range(48):
            self.assertIsNone(step(i))
        self.assertEqual(net.decoder.run, 1)
        self.assertIsNone(step(48))
        self.assertEqual(net.stage, "stride")
        self.assertIsNone(step(49, valid=lambda: False))
        self.assertEqual((net.stage, net.decoder.run), ("expired",0))
        self.assertIsNone(step(50))
        self.assertIsNone(step(51))
        self.assertEqual(step(52)['cls'], 'index_click')
        for i in range(53,82):
            self.assertIsNone(step(i, catch_up=(i<66)))
        self.assertEqual(step(82)['cls'], 'index_click')
        self.assertEqual(len(net.history),48)
        self.assertIsNotNone(net.quiet.value)

    def test_queue_delay_preserves_features_and_stall_releases(self):
        from types import SimpleNamespace
        actions, logs = [], []
        now = [0]
        clock = lambda: now[0]
        def log(event, **fields):
            logs.append(event)
        drag = DragSwitch(RLock(), actions.append, clock, log)
        net = P01(recall=True, stride=2)
        net._predict = lambda ref: np.eye(6)[[0,0]]
        live = TrialLive(net,None,lambda *args:False,.25,(True,True,True),clock,log,drag,True)
        def frame(i):
            return SimpleNamespace(data=np.zeros((9,12)),count=12,ts_ms=i*24)
        for i in range(48):
            now[0] = i*24
            live.push(frame(i))
        live._scroll(True)
        now[0] += 160
        live.push(frame(48),received_ms=now[0]-140)
        live.check_inference()
        self.assertTrue(live.scrolling)
        self.assertEqual((net.stage,len(net.history)),('catch_up',48))
        now[0] += 140
        live.check_inference()
        self.assertFalse(live.scrolling)
        self.assertNotIn('pipeline_reset',logs)
        live.push(frame(49))
        for imu in [False,True]:
            drag.packet(imu,1000)
        drag.toggle(2,lambda:True)
        now[0] += 301
        live.check_inference()
        self.assertEqual(actions,[True,False])
        live.push(frame(55))
        self.assertIn('pipeline_reset',logs)
        self.assertEqual(len(net.history),1)

    def test_combined_pinch_evidence(self):
        from p01_tcn import ClickRecall
        eye = np.eye(6)
        def play(mode, target=2, support=.65, votes=3, silence=0, switch=None):
            dec = ClickRecall()
            seq = [(eye[0]*(1-support)+eye[4]*support, eye[4])]*votes
            seq += [(eye[0], eye[0])]*silence
            seq += [(eye[target],eye[target])]*2
            results = []
            for i,(p,q) in enumerate(seq):
                current = switch if switch and i >= votes else mode
                r = dec.step_pair(p,q,current,i*.048)
                if r:
                    results.append(r[0])
            return results
        for mode in ('MOVE','SCROLL','DRAG'):
            for k in (1,2):
                self.assertEqual(play(mode,k),[4])
                self.assertEqual(play(mode,k,support=.1),[] if mode=='DRAG' else [k])
        self.assertEqual(play('MOVE',votes=2),[2])
        self.assertEqual(play('MOVE',silence=14),[2])
        self.assertEqual(play('SCROLL',switch='DRAG'),[])
        self.assertEqual(play('FROZEN'),[])
        self.assertEqual(play('BLOCKED'),[])

    def test_invalid_drag_click_does_not_consume_release(self):
        from p01_tcn import ClickRecall
        d = ClickRecall()
        a = np.eye(6)
        out = []
        for i,k in enumerate([2,2,4,4,4]):
            result = d.step_pair(a[k],a[k],'DRAG',i*.048)
            if result:
                out.append(result[0])
        self.assertEqual(out,[4])

    def test_combined_double_drags_once_and_rescued_pinch_releases(self):
        from types import SimpleNamespace
        now = [1000]
        clock = lambda: now[0]
        buttons, clicks, logs = [], [], []
        def log(event, **fields):
            logs.append(event)
        drag = DragSwitch(RLock(),buttons.append,clock,log)
        model = P01(recall=True,stride=2)
        live = TrialLive(model,None,lambda *a: clicks.append(a),.25,(True,True,True),clock,log,drag,True)
        def packet(i,k):
            now[0] += 24
            for imu in [False,True]:
                drag.packet(imu,now[0])
            model._predict = lambda ref: np.eye(6)[[k,k]] if k>=0 else np.array([[.35,0,0,0,.65,0],np.eye(6)[4]])
            live.push(SimpleNamespace(data=np.zeros((9,12)),count=12,ts_ms=i*24))
        for i,k in enumerate([0]*47+[4]*5+[0]*30+[2]*5+[0]*30+[-1]*7+[2]*5):
            packet(i,k)
        self.assertEqual(buttons,[True,False])
        self.assertEqual(clicks,[])
        self.assertEqual(logs.count("scroll_to_drag"),1)
        self.assertIn("pinch_rescue",logs)
        self.assertFalse(live.scrolling or drag.active)

    def test_pinch_tail_cannot_cancel_scroll_to_drag(self):
        from p01_tcn import ClickRecall
        a = np.eye(6)
        dec = ClickRecall()
        for i in range(3):
            result = dec.step_pair(a[4],a[4],"MOVE",i*.024)
        self.assertEqual(result[0],4)
        for i in range(1,31):
            p,q = (.65*a[4]+.35*a[0],a[4]) if i<20 else (a[0],a[0])
            if i>=29:
                p=q=a[2]
            result = dec.step_pair(p,q,"SCROLL",(i+2)*.024)
        self.assertEqual(result[0],2)

    def test_direct_pinch_needs_support_and_rearms_after_release(self):
        from p01_tcn import ClickRecall
        a = np.eye(6)
        for mode, support, n in [('DRAG', .31, 5), ('MOVE', .76, 6), ('SCROLL', .76, 6)]:
            d = ClickRecall()
            p = (1-support)*a[0]+support*a[4]
            seq = [d.step_pair(p,a[4],mode,i*.048) for i in range(n)]
            self.assertEqual(seq[:-1],[None]*(n-1))
            self.assertEqual(seq[-1][0],4)
            self.assertEqual(d.reason['rule'],'pinch_direct')
            for i in range(n,50):
                self.assertIsNone(d.step_pair(a[4],a[4],'MOVE',i*.048))
            for i in [50,51]:
                self.assertIsNone(d.step_pair(a[0],a[0],'MOVE',i*.048))
            self.assertEqual([d.step_pair(a[4],a[4],'MOVE',i*.048) for i in (52,53,54)][-1][0],4)

    def test_no_quiet_only_or_gapped_release(self):
        from p01_tcn import ClickRecall
        a = np.eye(6)
        d = ClickRecall()
        for i in range(12):
            self.assertIsNone(d.step_pair(a[0],a[4],'DRAG',i*.048))
        d = ClickRecall()
        for i in (0,1,2,3,6,7,8,9):
            self.assertIsNone(d.step_pair(.4*a[4]+.6*a[0],a[4],'DRAG',i*.048))
        self.assertIsNone(d.step_pair(a[4],a[4],'FROZEN',.48))

    def test_stale_release_cannot_toggle_scroll(self):
        drag = DragSwitch(RLock(),self.fail,lambda:1000,lambda *a,**kw:None)
        live = TrialLive(P01(recall=True),None,self.fail,.25,(True,True,True),
                         lambda:1000,lambda *a,**kw:None,drag,True)
        live.last_packet_ms = 1000
        live._event(dict(cls='pinch',t=3.,expected_mode='DRAG'),lambda:True)
        self.assertFalse(live.scrolling)
