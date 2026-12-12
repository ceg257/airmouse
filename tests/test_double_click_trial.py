from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "infer"))
from double_click_trial import BufferedLeftClick, SpectralPairModel


class FixedScores:
    cap_ms = 336
    ticks = (6, 8, 10, 12, 14)
    threshold = .5

    def __init__(self, score):
        self.score = score

    def margin(self, _slot, _vector):
        return self.score


class ReadyFeatures:
    def vector(self, *_args):
        return np.zeros(205)


class EmptyFeatures:
    def vector(self, *_args):
        return None


class DoubleClickTrialTests(unittest.TestCase):
    def make_trial(self, score, latest, features=None):
        trial = BufferedLeftClick(FixedScores(score))
        trial.features = features or ReadyFeatures()
        trial.last_sample = latest
        trial.aux_times.append(.6)
        trial.aux_values.append((0., 0., 0.))
        return trial

    def test_cached_prefix_submits_one_pair(self):
        trial = self.make_trial(.8, 1.192)
        trial.offer_first(1., 1200)
        requests, _ = trial.step(lambda: 1200)
        pair, = requests
        self.assertEqual(pair.pulse_times(), (1200, 1248))
        trial.offer_first(1., 1260)
        self.assertIsNone(trial.pending)
        trial.offer_first(2.4, 2440)
        self.assertIsNotNone(trial.pending)

    def test_last_rejected_prefix_commits_single(self):
        trial = self.make_trial(.1, 1.336)
        trial.offer_first(1., 1340)
        requests, scores = trial.step(lambda: 1340)
        single, = requests
        self.assertEqual(single.pulse_times(), (1340,))
        self.assertEqual(len(scores), 5)

    def test_late_confidence_commits_only_single(self):
        trial = self.make_trial(.8, 1.192)
        trial.offer_first(1., 1200)
        requests, _ = trial.step(lambda: 1500)
        single, = requests
        self.assertEqual(single.origin, "timeout")
        self.assertEqual(single.pulse_times(), (1500,))

    def test_rejections_accumulate_across_packets(self):
        trial = self.make_trial(.1, 1.)
        trial.offer_first(1., 1000)
        for tick in trial.model.ticks:
            trial.last_sample = 1 + tick * .024
            requests, scores = trial.step(lambda: 995 + tick * 24)
            self.assertEqual(len(scores), 1)
            self.assertEqual(len(requests), int(tick == 14))
        self.assertEqual(requests[0].origin, "f1")
        self.assertIsNone(trial.pending)

    def test_disconnect_cancels_buffer(self):
        trial = self.make_trial(.8, 1.1)
        trial.offer_first(1., 1160)
        trial.cancel(1170)
        self.assertEqual(trial.step(lambda: 1550)[0], ())

    def test_missing_features_wait_for_timeout(self):
        trial = self.make_trial(.8, 1.2, EmptyFeatures())
        trial.offer_first(1., 1200)
        requests, scores = trial.step(lambda: 1300)
        self.assertEqual(requests, ())
        self.assertEqual(scores, [])
        # 超时由仲裁器兜底，只发一次单击
        requests, _ = trial.step(lambda: 1500)
        single, = requests
        self.assertEqual(single.count, 1)

    def test_late_f1_from_same_movement_is_absorbed(self):
        trial = self.make_trial(.8, 1.2)
        trial.offer_first(1., 1200)
        requests, _ = trial.step(lambda: 1300)
        pair, = requests
        self.assertEqual(pair.count, 2)
        self.assertTrue(trial.offer_first(1.5, 1500))  # 500ms 内：被吸收
        self.assertEqual(trial.absorbed, 1)
        # 超过关联窗的候选仍可建立新 episode
        self.assertFalse(trial.offer_first(2.4, 2400))
        self.assertIsNotNone(trial.pending)


class PackagedWeightsTests(unittest.TestCase):
    def test_packaged_weights_load(self):
        path = Path(__file__).resolve().parents[1] / "weights" / "spectral_svm_f1_shadow.npz"
        model = SpectralPairModel(path)
        self.assertEqual(model.ticks, (6, 8, 10, 12, 14))
        self.assertEqual(model.cap_ms, 336)


if __name__ == "__main__":
    unittest.main()
