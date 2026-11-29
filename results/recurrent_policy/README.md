# Recurrent (GRU) vs Feedforward Warm-Start Optimizer Controllers

This experiment tests whether giving the optimizer controller explicit memory
(`GRUCell(inputs, 16) -> Linear(16, outputs)`) improves over the existing
memoryless feedforward controller (`Linear(inputs, 16) -> Tanh -> Linear(16, outputs)`)
under the POMDP framing, across all four optimizers (SGD, Adam, AdamW, RMSprop)
on both the **regular** and **extreme** biased-ordering suites.

## Design

- **Architecture**: Single-layer `nn.GRUCell(inputs, 16)` followed by
  `nn.Linear(16, outputs)` (1,347 parameters for SGD, 1,412 for Adam/AdamW/RMSprop;
  vs 211 / 244 for the feedforward MLP). Hidden state is zero-initialized at the
  start of each 40-step episode and cleared after every rollout.
- **Warm-start initialization**: Zero output-head weights and exact same
  inverse-tanh output-head biases as `results/warm_start` (regular suite, from
  regular-tuned fixed configs) and `results/extreme_warm_start` (extreme suite,
  from extreme-retuned fixed configs). Unit tests verify update-0 action means
  match the feedforward warm-start policies identically (`max_abs_diff == 0.0`).
- **Training**: 40 new recurrent policies (2 suites × 4 optimizers × 5 paired
  seeds `338–342`), trained for 500 updates × 8 episodes with full 40-step BPTT
  through the GRU, Adam lr 0.003, grad clip 1.0, paired `i`/`i+4` baseline, and
  identical episode seeds, ordering schedules, and development checkpoint
  selection (`[0, 25, 50, 100, 200, 300, 400, 500]`) as `warm_start` (regular)
  and `extreme_warm_start` (extreme).
- **Fresh paired evaluation**: All comparators (`fixed`, `warm_ff`, `warm_gru`)
  were evaluated fresh on this CPU (1 torch thread, batches of 4 test seeds) on
  the exact same test seeds (`1900000–1900019` for regular, `1920000–1920019` for
  extreme). Zero test failures occurred across all variants and suites.
- **Uncertainty**: Paired differences (`warm_gru - warm_ff` and
  `warm_gru - fixed`) are computed per matched policy seed (338–342), with
  95% two-stage paired hierarchical bootstrap confidence intervals over
  `(policy_seeds × test_seeds)` (`10,000` resamples) and seed win counts out of 5.

## Headline Findings

1. **Regular biased orderings (9 orders)**: Controller memory does **not** pay
   off. GRU policies beat tuned fixed baselines on 5/5 seeds for all four
   optimizers (+0.29 to +2.44 pp), but match or slightly trail feedforward warm
   starts across all four optimizers (SGD −0.06 pp, Adam −0.15 pp, AdamW −0.27 pp,
   RMSprop +0.03 pp; every 95% CI spans 0).
2. **Extreme biased orderings (7 orders)**: Memory pays off selectively for
   **SGD**, which gains **+1.61 pp** over warm feedforward (95% CI `[+0.07, +3.26]`,
   4/5 seeds; +10.11 pp over fixed), driven by multi-regime non-stationary
   orderings: `class_sorted` (+5.48 pp, 4/5), `staircase` (+5.32 pp, 5/5),
   `alternating_halves` (+3.08 pp, 4/5), and `single_late` (+2.36 pp, 4/5).
   Adaptive optimizers see no overall benefit from controller memory: Adam
   (−0.20 pp, 2/5) and AdamW (+0.24 pp, 2/5) are statistically indistinguishable
   from feedforward, while RMSprop degrades (−1.04 pp, 95% CI `[−1.95, −0.32]`,
   0/5 seeds).

## Summary Tables

### Regular Suite — 9 Biased Orderings

| Optimizer | Fixed (%) | Warm FF (%) | **Warm GRU (%)** | GRU − FF (pp, 95% CI, wins) | GRU − Fixed (pp, wins) |
|---|---:|---:|---:|---:|---:|
| SGD | 88.36 | 90.86 ± 0.38 | **90.80 ± 0.75** | -0.06 [-0.62, +0.53] (3/5) | +2.44 (5/5) |
| Adam | 91.51 | 92.69 ± 0.26 | **92.54 ± 0.39** | -0.15 [-0.41, +0.10] (2/5) | +1.04 (5/5) |
| AdamW | 91.51 | 92.66 ± 0.29 | **92.39 ± 0.37** | -0.27 [-0.62, +0.05] (1/5) | +0.89 (5/5) |
| RMSprop | 92.37 | 92.63 ± 0.08 | **92.66 ± 0.08** | +0.03 [-0.06, +0.11] (4/5) | +0.29 (5/5) |

### Extreme Suite — 7 Biased Orderings

| Optimizer | Fixed (%) | Warm FF (%) | **Warm GRU (%)** | GRU − FF (pp, 95% CI, wins) | GRU − Fixed (pp, wins) |
|---|---:|---:|---:|---:|---:|
| SGD | 61.32 | 69.81 ± 1.23 | **71.42 ± 1.22** | +1.61 [+0.07, +3.26] (4/5) | +10.11 (5/5) |
| Adam | 65.91 | 74.47 ± 1.20 | **74.27 ± 1.25** | -0.20 [-1.14, +0.75] (2/5) | +8.37 (5/5) |
| AdamW | 65.91 | 74.90 ± 1.80 | **75.15 ± 2.08** | +0.24 [-1.43, +2.11] (2/5) | +9.24 (5/5) |
| RMSprop | 70.22 | 71.65 ± 1.36 | **70.61 ± 0.89** | -1.04 [-1.95, -0.32] (0/5) | +0.39 (3/5) |

Full tables (including mixed, all-orderings, and per-ordering breakdowns) are in
[`tables.md`](tables.md); raw aggregates are in `summary.csv`, `comparisons.csv`,
`policy_seed_scores.csv`, `training_summary.csv`, and `drift.csv`.

## Reproduce

```bash
.venv/bin/python experiments/recurrent_policy/test_recurrent.py
.venv/bin/python experiments/recurrent_policy/experiment.py launch --suite all --workers 8
```
