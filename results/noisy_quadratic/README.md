# Noisy quadratic: partial schedule recovery

The CPU-trained REINFORCE controller learned a declining learning rate and
closed **90.1%** of the terminal-loss gap between the best constant LR and
the analytic open-loop optimum. It did not recover the exact schedule.
See the [experiment protocol and derivation](../../experiments/noisy_quadratic).

| Method | Terminal loss per coordinate |
| --- | ---: |
| Best constant LR (0.03407; exact expectation) | 0.011594 |
| Learned feedback policy (five-seed average) | 0.010342 |
| Optimal schedule (exact expectation) | 0.010204 |

![Learned, optimal, and best constant learning rates and loss curves](schedule_comparison.png)

The mean learned LR starts at 0.0776 (oracle: 0.1000) and ends at 0.0177
(oracle: 0.0204). Log-LR RMSE averaged 0.118 across policy seeds (range:
0.042–0.275). Every seed beat the best constant rate, but the weakest seed
closed only 56.6% of the gap. The best two feedback seeds slightly beat the
open-loop reference; replaying their mean LR schedules open-loop did not.
The oracle is not a bound on controllers that see realized losses and
gradients. Across all five seeds, the mean-LR open-loop replay loss was
0.010391.

- [Run settings and aggregate metrics](summary.json)
- [Per-seed metrics](per_seed.csv)
- [Per-step learning rates and loss trajectories](trajectories.csv)
