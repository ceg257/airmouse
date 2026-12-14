import unittest
import sys
from pathlib import Path
from types import SimpleNamespace
from threading import RLock

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / k) for k in ("infer","tools")]
from f1_double_click_trial import wheel_delta, TrialCursor, DragSwitch
from evaluate_trial import evaluate


class ExperimentTests(unittest.TestCase):
    def test_axes(self):
        self.assertEqual(wheel_delta("vertical",8,3),3)
        self.assertEqual(wheel_delta("horizontal",8,3),8)
        self.assertEqual(wheel_delta("slider",8,3),-8)
        self.assertEqual(wheel_delta("slider",0,3),0)

    def test_hud_transitions(self):
        states=[]
        cursor=TrialCursor(None,SimpleNamespace(acc=[0,0]),None,200,100,80,None)
        cursor.notify=states.append
        cursor.drag=DragSwitch(RLock(),lambda down:None,lambda:0,lambda *a,**kw:None)
        cursor.enabled=lambda:False
        cursor.tick(0)
        cursor.enabled=lambda:True
        cursor.tick(0)
        cursor.tick(0)
        cursor.mode(False,True)
        cursor.tick(0)
        cursor.mode(False,False)
        cursor.drag.packet(True,0)
        cursor.drag.packet(False,0)
        cursor.drag.toggle(0,lambda:True)
        cursor.tick(0)
        cursor.drag.release("freeze")
        cursor.mode(True,False)
        cursor.tick(0)
        self.assertEqual(states,["WAIT","MOVE","SCROLL","DRAG","FROZEN"])

    def test_denominators(self):
        report=evaluate(["expected,actual,desktop_success,latency_ms,duration_s,false_triggers",
                         "single,single,1,210,,","single,double,0,300,,","single,unknown,,,,",
                         "double,none,0,,,","background,,,,120,1"])
        self.assertEqual(report["by_class"]["single"]["recall"],.5)
        self.assertEqual(report["by_class"]["double"]["misses"],1)
        self.assertEqual(report["overall"]["latency_ms"]["p50"],210)
        self.assertEqual(report["background"]["per_hour"],30)
