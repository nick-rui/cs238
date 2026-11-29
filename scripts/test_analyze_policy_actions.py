import unittest
from types import SimpleNamespace

import numpy as np

from analyze_policy_actions import analyze, crossed_weights, event_windows


class PolicyActionTest(unittest.TestCase):
    def test_switch_uses_first_decision_at_or_after_boundary(self):
        events = [{"start": 0, "end": 16}, {"start": 16, "end": 32}, {"start": 32, "end": 40}]
        windows = event_windows(events, 5, 8)
        self.assertEqual([batch for batch, _ in windows], [16])
        np.testing.assert_array_equal(windows[0][1], [2, 3, 4, 5, 6])

    def test_window_excludes_neighboring_switch(self):
        events = [{"start": 30, "end": 40}, {"start": 40, "end": 70}]
        self.assertEqual([batch for batch, _ in event_windows(events, 5, 20)], [40, 70])

    def test_aligned_jump_pairs_time_and_filters_failed_episode(self):
        stress = SimpleNamespace(
            ORDERS=["mixed", "biased"], SEEDS=[10, 11],
            stream=lambda _, order: (None, [{"start": 16, "end": 40}] if order == "biased" else [], None),
        )
        data = np.zeros((2, 2, 2, 8, 6))
        data[:, :, 0, 4:, 0] = 1
        data[:, :, 1, 4:, 0] = 3
        data[:, :, 1, 3, 4] = 0.5
        data[:, :, 1, 4, 4] = -0.5
        data[1, 0, 1, 4:, 0] = 900
        active = np.ones(data.shape[:-1], dtype=bool)
        active[1, 0, 0, 4] = False
        weights = crossed_weights(2, 2, 128, np.random.default_rng(238))
        paths, bins, result = analyze(stress, data, active, weights)
        self.assertEqual(result["eligible_boundaries"][0]["decision_delay_batches"], 4)
        self.assertEqual(result["paired_windows"], 3)
        self.assertEqual(result["positive_to_negative_memory_cosine"], 3)
        np.testing.assert_array_equal(paths[:, 2, 0, 0], [3, 1])
        np.testing.assert_array_equal(bins[0, 0], [2, 2, 2])
        self.assertEqual(result["paired_switch_jump"]["memory_cosine"]["mean"], -1)


if __name__ == "__main__":
    unittest.main()
