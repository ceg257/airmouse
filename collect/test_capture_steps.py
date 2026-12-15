"""Hardware-free end-to-end recovery test with real recorder and QC."""
import os
os.environ['QT_QPA_PLATFORM']='offscreen'
import tempfile
import unittest
import numpy as np
from PySide6.QtWidgets import QApplication, QWidget, QMessageBox
from guided_capture import Guide
from wave_core import Engine
from capture_steps import TASKS

class WizardTest(unittest.TestCase):
    def test_three_wears(self):
        app=QApplication.instance() or QApplication([])
        owner=QWidget()
        e=owner.engine=Engine(source='SIMULATED')
        e.connected=True
        e.new_segment()
        stamp=0
        rng=np.random.default_rng(10)
        def feed():
            nonlocal stamp
            stamp+=24
            x=rng.integers(-100,100,(12,9),dtype=np.int16)
            x[:,2]=0 if stamp<1200 else x[:,2]
            e.receive(16,stamp,x)
        def wizard():
            g=Guide(owner)
            g.timer.stop()
            g.ask=lambda *_: QMessageBox.StandardButton.No
            g.task.setCurrentIndex(g.task.findData('multi'))
            g.identity.setText('P02_wear01')
            g.show()
            app.processEvents()
            return g
        with tempfile.TemporaryDirectory() as tmp:
            owner.config=dict(output=tmp,subject='P01_wear01')
            g=wizard()
            self.assertIn('12 分 03',g.overview.text())
            for _ in range(45): feed()
            g.check_live(1)
            self.assertIn('ch3',g.live_warning.text())
            for _ in range(50): feed()
            g.check_live(3)
            self.assertTrue(g.live_warning.isHidden())
            for role in TASKS['multi'][1]:
                self.assertEqual(g.mode.currentData(),role)
                if role=='test_move':
                    feed()
                    g.begin()
                    g.finish('user_stop')
                    self.assertIn(role,g.remaining())
                feed()
                g.begin()
                self.assertTrue(g.active)
                while g.active:
                    for phase in range(3):
                        feed()
                        if phase: g.set_phase(phase)
                        g.on_painted()
                    feed()
                    g.advance_trial()
                self.assertNotIn(role,g.remaining(),g.history)
            self.assertEqual(g.times,[2,20,3])
            g.close()
            g=wizard()
            self.assertIn('6/6',g.overview.text())
            self.assertIn('待复核',g.overview.text())
            for i in (2,3):
                g.identity.setText(f'P02_wear0{i}')
                self.assertEqual(len(g.remaining()),6)
                self.assertEqual(g.mode.currentData(),'rest')
            g.task.setCurrentIndex(g.task.findData('click'))
            self.assertEqual(g.mode.count(),2)
            self.assertIn('14 分 00',g.overview.text())
            g.close()
            e.shutdown()

if __name__=='__main__':
    unittest.main()
