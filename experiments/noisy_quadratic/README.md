# Can REINFORCE recover an analytic SGD schedule?

Run on CPU from the repository root:

```sh
.venv/bin/python experiments/noisy_quadratic/run.py --out results/noisy_quadratic_replay
.venv/bin/python -m unittest discover -s scripts -p test_noisy_quadratic.py
```

The runner refuses an existing output directory. The checked-in run is in
[`results/noisy_quadratic`](../../results/noisy_quadratic).

## Analytic reference

Use the isotropic quadratic `L(theta) = ||theta||² / (2d)` with `d = 128`,
initial coordinates `1/3`, and noisy direction `g = theta + epsilon`, where
each coordinate of `epsilon` is independently standard normal at every
update. Equivalently, this is the gradient of the unnormalized quadratic plus
unit noise, with loss reported per coordinate. The initial noise RMS norm is
three times the true gradient norm. Run 40 plain SGD updates.

For a deterministic schedule, let `q_t = E[||theta_t||²]/d`, so
`q_(t+1) = (1 - eta_t)² q_t + eta_t²`. Every fixed-rate transition is
nondecreasing in its input `q_t`, so choosing its one-step minimizer cannot
hurt any later step. Thus `eta_t = q_t / (1 + q_t)` is globally optimal for
the finite-horizon open-loop problem. With `q_0 = 1/9`, this gives
`eta_t = 1/(10 + t)` for zero-based update `t`, and terminal loss `1/98`.
All oracle rates and successive multipliers fit within the policy's action
limits, including its initial LR of 0.1.

For constant `eta`, writing `r = 1 - eta` gives
`q_T = r^(2T) q_0 + eta/(2-eta) (1 - r^(2T))`. The derivative divided by
`2T r^(2T-1)` is
`-q_0 + eta/(2-eta) + (1-r^(2T))/(T (1+r)² r^(2T-1))`.
It increases on the allowed interval, so bisection finds the global
constant optimum. This baseline can set its LR directly within
`[0.001, 0.3]`; it is not subject to the policy's starting multiplier.

## Controller and comparison

The experiment uses the SGD `lr_only` policy, sampling rule, learning-rate
transform, and leave-one-out REINFORCE update shared with the recovery study.
Momentum and decay are zero. The decay feature uses the lower bound of its
usual log-scale encoding, and both gradient alignment features refer to the
previous gradient (the SGD buffer with momentum and decay fixed to zero).
As in the recovery study, the inspected noisy gradient is reused in the next
update. The policy chooses an LR every SGD step rather than every five.

The reward is normalized loss decrease. It telescopes to a constant minus
terminal loss (up to positive scaling), so the training objective matches the
oracle's objective; this deliberately replaces the paper's log-loss and
trajectory-shaping reward. The policy never observes the oracle schedule.
Train five policy seeds, 2,000 Adam updates each, with 64 independent episodes
per update. Evaluate the final policy's deterministic action means on the
same disjoint set of 4,096 noise paths for each policy seed. Compare those
feedback-policy rollouts with the two analytic open-loop references, and
report the exact open-loop loss from replaying each seed's mean LR sequence.

The analytic optimum is for open-loop schedules, not a lower bound on
feedback policies that see realized losses and gradients. This is a
proof-of-concept test of learning a navigation policy under noisy gradients,
not evidence for using this controller at frontier training scale.
