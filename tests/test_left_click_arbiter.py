import unittest

from infer.left_click_arbiter import LeftClickArbiter


class LeftClickArbiterTests(unittest.TestCase):
    def test_first_is_held_and_times_out_once(self):
        left = LeftClickArbiter()
        left.offer("turn-1", "f1", 500, 96)
        self.assertEqual(left.next_deadline, 596)
        left.advance(595)
        self.assertEqual(left.drain(), ())
        left.advance(596)
        single, = left.drain()
        self.assertEqual(single.pulse_times(), (596,))
        self.assertFalse(left.confirm_double("turn-1", "f1", 597))
        self.assertEqual(left.drain(), ())

    def test_available_pair_is_one_request_with_two_clicks(self):
        left = LeftClickArbiter()
        left.offer("turn-1", "f1", 500, 0)
        self.assertTrue(left.confirm_double("turn-1", "f1", 500))
        left.advance(500)
        pair, = left.drain()
        self.assertEqual(pair.pulse_times(), (500, 548))
        self.assertFalse(left.confirm_double("turn-1", "f1", 525))
        self.assertEqual(left.drain(), ())

    def test_unconfirmed_early_does_not_invent_a_single(self):
        left = LeftClickArbiter()
        left.offer("turn-1", "early", 100, 336)
        left.advance(436)
        self.assertEqual(left.drain(), ())
        left.offer("turn-1", "f1", 480, 30)
        left.advance(510)
        single, = left.drain()
        self.assertEqual(single.pulse_times(), (510,))

    def test_early_retry_after_timeout_does_not_reopen_episode(self):
        left = LeftClickArbiter()
        left.offer("turn-1", "early", 100, 336)
        left.advance(436)
        left.offer("turn-1", "early", 445, 336)
        self.assertFalse(left.confirm_double("turn-1", "early", 451))
        self.assertEqual(left.drain(), ())
        left.offer("turn-1", "f1", 480, 30)
        left.advance(510)
        single, = left.drain()
        self.assertEqual(single.pulse_times(), (510,))

    def test_early_pair_consumes_only_same_episode_first(self):
        left = LeftClickArbiter()
        left.offer("turn-1", "early", 100, 336)
        self.assertTrue(left.confirm_double("turn-1", "early", 230))
        left.offer("turn-1", "f1", 310, 336)
        left.offer("turn-2", "f1", 420, 30)
        left.advance(450)
        pair, next_single = left.drain()
        self.assertEqual(pair.pulse_times(), (230, 278))
        self.assertEqual(next_single.pulse_times(), (450,))
        self.assertEqual(left.absorbed_f1, 1)

    def test_f1_owner_blocks_expired_or_duplicate_early_scores(self):
        left = LeftClickArbiter()
        left.offer("turn-1", "early", 100, 336)
        left.offer("turn-1", "f1", 193, 104)
        self.assertFalse(left.confirm_double("turn-1", "early", 240))
        self.assertTrue(left.confirm_double("turn-1", "f1", 240))
        pair, = left.drain()
        self.assertEqual(pair.pulse_times(), (240, 288))

    def test_reset_clears_buffered_clicks(self):
        left = LeftClickArbiter()
        left.offer("turn-1", "f1", 100, 336)
        left.reset(210)
        left.advance(500)
        self.assertEqual(left.drain(), ())
        self.assertIsNone(left.next_deadline)

    def test_invalid_clock_or_wait_does_not_create_pending_request(self):
        left = LeftClickArbiter()
        with self.assertRaises(ValueError):
            left.offer("turn-1", "f1", 100, float("nan"))
        with self.assertRaises(ValueError):
            left.offer("turn-1", "f1", float("inf"), 10)
        self.assertIsNone(left.next_deadline)


if __name__ == "__main__":
    unittest.main()
