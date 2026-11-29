"""Analytic and end-to-end tests for the noisy SGD sanity check."""

import csv
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

from experiments.noisy_quadratic import run


class NoisyQuadraticTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_optimal_schedule_reaches_the_closed_form_and_is_feasible(self):
        schedule = run.optimal_schedule()
        q = 1 / (1 / run.Q0 + np.arange(run.STEPS + 1))
        np.testing.assert_allclose(run.expected_loss(schedule), q / 2, rtol=1e-12)
        ratios = schedule / np.r_[run.START_LR, schedule[:-1]]
        self.assertTrue(np.all((0.5 < ratios) & (ratios < 2)))
        self.assertTrue(np.all((run.MIN_LR < schedule) & (schedule < run.MAX_LR)))
        for step in range(run.STEPS):
            trial = schedule.copy()
            trial[step] *= 1.05
            self.assertGreater(run.expected_loss(trial)[-1], q[-1] / 2)

    def test_best_constant_matches_grid_minimum(self):
        rate = run.best_constant_lr()
        exact_loss = run.expected_loss([rate] * run.STEPS)[-1]
        grid = np.linspace(run.MIN_LR, run.MAX_LR, 10001)
        grid_loss = (
            (1 - grid) ** (2 * run.STEPS) * run.Q0
            + grid / (2 - grid) * (1 - (1 - grid) ** (2 * run.STEPS))
        ) / 2
        self.assertLessEqual(exact_loss, grid_loss.min())
        self.assertLess(grid_loss.min() - exact_loss, 1e-8)

    def test_rollout_matches_expectation_and_rewards_telescope(self):
        noise = torch.randn(run.STEPS, 1024, run.DIM,
                            generator=torch.Generator().manual_seed(20))
        schedule = run.optimal_schedule()
        _, loss, logs, reward = run.rollout(noise, schedule=schedule)
        self.assertIsNone(logs)
        np.testing.assert_allclose(
            loss.mean(0).numpy(), run.expected_loss(schedule), rtol=0.025,
        )
        torch.testing.assert_close(reward.sum(1), (loss[:, 0] - loss[:, -1]) / loss[:, 0])

    def test_cpu_run_writes_comparison_and_refuses_existing_folder(self):
        with tempfile.TemporaryDirectory() as root, patch.object(run, "POLICY_SEEDS", (338,)):
            out = Path(root) / "run"
            run.experiment(out, updates=2, batch_size=4, eval_episodes=16)
            self.assertEqual(
                {p.name for p in out.iterdir()},
                {"per_seed.csv", "trajectories.csv", "summary.json", "schedule_comparison.png"},
            )
            with (out / "trajectories.csv").open() as file:
                rows = list(csv.DictReader(file))
            self.assertEqual(len(rows), run.STEPS + 1)
            self.assertAlmostEqual(float(rows[-1]["optimal_expected_loss"]), 1 / 98)
            with self.assertRaises(FileExistsError):
                run.experiment(out, updates=2, batch_size=4, eval_episodes=16)


if __name__ == "__main__":
    unittest.main()
