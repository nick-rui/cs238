"""Checks for the balanced ordering intervention and fixed-weight noise probe."""

import math
import sys
import unittest
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import analyze_ordering_bias_sweep as analysis  # noqa: E402
import ordering_bias_sweep as sweep  # noqa: E402


class OrderingBiasSweep(unittest.TestCase):
    def test_same_draws_and_target_quota_at_every_dose(self):
        for seed in sweep.SMOKE_SEEDS:
            ext = sweep.gen.r.extreme
            mixed = ext.stream(seed, "mixed")[0]
            sorted_ids = ext.stream(seed, "class_sorted")[0]
            target = sweep.gen.e.y[sorted_ids[:, 0]]
            self.assertTrue(torch.equal(sweep.stream(seed, 0), mixed))
            self.assertTrue(torch.equal(sweep.stream(seed, sweep.BS), sorted_ids))
            for q in sweep.QUOTAS:
                ids = sweep.stream(seed, q)
                self.assertEqual(ids.shape, mixed.shape)
                self.assertTrue(torch.equal(ids.flatten().sort().values, mixed.flatten().sort().values))
                matches = sweep.gen.e.y[ids] == target[:, None]
                self.assertTrue((matches.sum(dim=1) >= q).all())

    def test_gradient_probe_preserves_mean_gradient_and_records_boundaries(self):
        seed = sweep.SMOKE_SEEDS[:1]
        zero = sweep.gradient_noise((0, "initial", seed))[1][0]
        pure = sweep.gradient_noise((sweep.BS, "initial", seed))[1][0]
        self.assertAlmostEqual(zero["gradient_mean_sq_norm"], pure["gradient_mean_sq_norm"], places=7)
        self.assertGreater(pure["gradient_variance"], zero["gradient_variance"])
        self.assertGreater(pure["within_block_gradient_cosine"], pure["boundary_gradient_cosine"])
        self.assertAlmostEqual(pure["mean_batch_label_kl"], math.log(sweep.CLASSES))

    def test_endpoint_bootstrap_reuses_paired_draws_across_doses(self):
        quotas, seeds, policies = [0, 64], [100, 200], [338, 339]
        design = dict(quotas=quotas, seeds=seeds, families=["SGD"], methods=sweep.METHODS,
                      policy_seeds=policies, references=["initial"])
        noise = [dict(quota=q, dose=q / 64, seed=s, reference="initial",
                      **dict.fromkeys(analysis.NOISE, 0)) for q in quotas for s in seeds]
        evals = [
            dict(quota=q, family="SGD", method=m, seed=s, policy_seed=p, failed="False",
                 accuracy=(.5 if p == -1 else .4 + s / 1000 + (p - 338) / 10 + q / 640))
            for q in quotas for m in sweep.METHODS for s in seeds
            for p in (policies if m in sweep.POLICIES else [-1])
        ]
        _, _, contrasts, _ = analysis.summarize(design, evals, noise)
        for row in contrasts:
            for field in ("gain_change_pp", "ci_low", "ci_high"):
                self.assertAlmostEqual(row[field], 10.)


if __name__ == "__main__":
    unittest.main()
