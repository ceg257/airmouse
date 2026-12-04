import csv
import os
import tempfile
import unittest

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')

import numpy as np
from PySide6.QtWidgets import QApplication, QMessageBox, QWidget

import replay_labels
from guided_capture import Guide
from wave_core import Engine


class SpaceGuideTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        directory = self.enterContext(tempfile.TemporaryDirectory())
        self.owner = QWidget()
        self.owner.config = dict(output=directory, subject='test')
        self.engine = Engine(source='SIMULATED')
        self.owner.engine = self.engine
        self.engine.connected = True
        self.engine.new_segment()
        self.stamp = 0
        self.feed_emg()
        self.guide = Guide(self.owner)
        self.guide.timer.stop()
        self.guide.ask = lambda *_: QMessageBox.StandardButton.No
        self.guide.timing.setCurrentIndex(1)
        self.guide.actions.setText('index_click')
        self.guide.reps.setValue(2)
        self.guide.begin()
        self.assertTrue(self.guide.active)
        self.addCleanup(self.finish_recording)
        self.assertFalse(self.guide._on_space(True))  # no recorded EMG yet
        self.feed_emg()

    def feed_emg(self):
        self.stamp += 24
        self.engine.receive(16, self.stamp, np.zeros((12, 9), dtype=np.int16))

    def finish_recording(self):
        self.guide.finish('user_stop')
        self.engine.shutdown()
        for writer in self.engine.writers:
            writer.thread.join(3)

    def read_events(self):
        with (self.guide.rec.path / 'events.csv').open(encoding='utf-8', newline='') as file:
            return list(csv.DictReader(file))

    def test_space_owns_progress_and_saves_two_pairs(self):
        guide = self.guide
        self.assertIsNone(guide.deadline)
        guide.tick()
        self.assertEqual(guide.index, 0)
        self.assertFalse(guide._on_space(False))
        self.assertTrue(guide._on_space(True))
        self.assertFalse(guide._on_space(True))
        self.assertFalse(guide._on_space(False))  # same EMG block, retry
        self.assertEqual(guide.index, 0)
        for trial in range(2):
            self.assertEqual(guide.index, trial)
            self.assertTrue(guide._on_space(True))
            self.feed_emg()
            self.assertTrue(guide._on_space(False))
        self.assertFalse(guide.active)
        rows = self.read_events()
        self.assertEqual((rows[0]['event'], rows[0]['label']), ('space_session_start', 'space_control'))
        self.assertEqual([row['event'] for row in rows if row['event'] in ('start', 'end')],
                         ['start', 'end', 'start', 'end'])
        labels, _ = replay_labels.load(guide.rec.path)
        self.assertEqual([(row['label'], row['source']) for row in labels],
                         [('index_click', 'key'), ('index_click', 'key')])
        self.assertFalse((guide.rec.path / 'events.edited.csv').exists())

    def test_pause_and_segment_change_discard_held_key(self):
        guide = self.guide
        self.assertTrue(guide._on_space(True))
        guide.suspend('manual_pause')
        guide.continue_trial()
        self.assertFalse(guide._on_space(False))
        self.assertTrue(guide._on_space(True))
        self.engine.new_segment()
        self.feed_emg()
        self.assertFalse(guide._on_space(False))
        self.assertTrue(guide.waiting)
        self.assertEqual(guide.index, 0)
        self.finish_recording()
        self.assertFalse(any(row['event'] in ('start', 'end') for row in self.read_events()))

    def test_gap_during_press_does_not_save_interval(self):
        self.assertTrue(self.guide._on_space(True))
        self.stamp += 180
        self.feed_emg()
        self.assertFalse(self.guide._on_space(False))
        self.assertTrue(self.guide.waiting)
        self.finish_recording()
        self.assertFalse(any(row['event'] in ('start', 'end') for row in self.read_events()))

    def test_gap_before_press_does_not_clip_replay_label(self):
        self.stamp += 1000
        self.feed_emg()
        self.assertTrue(self.guide._on_space(True))
        self.feed_emg()
        self.assertTrue(self.guide._on_space(False))
        self.finish_recording()
        labels, _ = replay_labels.load(self.guide.rec.path)
        self.assertEqual(len(labels), 1)
        self.assertAlmostEqual(labels[0]['end'] - labels[0]['start'], .024)


if __name__ == '__main__':
    unittest.main()
