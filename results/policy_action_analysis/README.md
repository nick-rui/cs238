# What do learned optimizers do at block switches?

This is a controlled MNIST proof of concept for using a learned policy to
navigate a loss landscape when the data order gives it abruptly changing,
noisy gradients. It is not evidence that these controllers are practical
for frontier training.

- [Block-switch trajectories](block_switches.pdf): policy observations and
  applied settings around switches, alongside the same decision times in the
  paired shuffled episode.
- [Action jumps by cosine change](cosine_sensitivity.pdf): the immediate
  action jump after subtracting the matched shuffled episode's jump, grouped
  by the change in gradient-to-memory cosine in the biased episode.
- [Numerical results](summary.json): point estimates, pointwise 95% bootstrap
  intervals, bin counts, and the exact eligible boundaries and timing offsets.
  The summary also includes gradient-to-previous-gradient cosine.

## What changes at a switch?

Gradient-to-memory alignment fell at switches in all four optimizers and
rebounded by the next decision. The mean crossed zero for SGD (0.19 to
−0.09), Adam (0.42 to −0.03) and AdamW (0.45 to −0.02), but not for RMSprop
(0.11 to 0.02). The matched shuffled episode showed no comparable dip.

The clearest action response was an **increase**, not a reset, in first
memory. The table subtracts the matched shuffled jump from each −1 to 0
switch jump. Brackets show 95% pointwise intervals; LR is expressed as a
relative percentage change.

| Optimizer | First memory (percentage points) | Learning rate (%) |
| --- | ---: | ---: |
| SGD | +8.23 [4.87, 11.83] | +2.43 [0.46, 4.59] |
| Adam | +0.86 [0.07, 1.84] | +2.20 [−5.37, 9.65] |
| AdamW | +1.01 [−0.19, 2.36] | +6.71 [−3.25, 18.95] |
| RMSprop | +1.94 [0.11, 3.68] | +5.88 [−2.29, 13.42] |

Among positive-to-negative alignment flips, first memory increased by
12.39 pp [4.43, 19.46] in SGD and 2.12 pp [0.47, 4.50] in Adam
relative to shuffle; the AdamW and RMSprop intervals included zero.
The LR intervals on these flips included zero for every optimizer. Across
all switches, weight decay and the second-memory action had no clear
immediate change relative to shuffle (all their intervals included zero).
These are not claims that those settings stayed constant.

The most useful follow-up would be a paired checkpoint replay that replaces
only the gradient-to-memory cosine at the first decision after a switch,
leaving the rest of the policy input unchanged. Comparing the resulting
actions and next-interval loss with an untouched replay would test whether
the cosine itself matters, rather than merely covarying with other inputs.

## Reproduction

```sh
.venv/bin/python scripts/analyze_policy_actions.py --jobs 3 --out results/policy_action_analysis_replay
```

The script creates a new directory and refuses an existing output path.
It uses the original extreme-order evaluations and additional-seed runs
(policy seeds 338–342, evaluation seeds 1920000–1920019), not policies
retrained on the extreme suite. SGD's saved traces contain both cosines.
For Adam, AdamW, and RMSprop, the script runs frozen checkpoints on the CPU
and uses observations and settings from the same replayed trajectory.
This avoids joining new observations to old settings where replay drifts.
The summary reports maximum absolute differences, the number of settings
outside a relative tolerance of 0.02% (absolute floor `1e-8`), and
active-status mismatches against the original traces. No policy is trained.

A switch is a boundary between blocks, including transitions to or from
mixed data, but not the beginning or end of the episode. Lag 0 is the first
decision whose observed minibatch comes from the new block (0–4 minibatches
after the boundary; the applied settings are recorded after the interval).
We use complete windows covering lags −2 to +2 with no other transition
after the first observation through the last. The shuffled episode uses the
same policy, episode seed, example multiset, and decision times. Both
trajectories must remain active throughout the window. Each eligible paired
window carries equal weight, so orderings with more eligible boundaries
contribute more. Bootstrap draws separately resample policy and episode
seeds, keeping all paired trajectories and their switches together.

Learning rates are log₂ ratios to the saved tuned fixed baseline. First
memory is momentum or β₁, in percentage-point differences from fixed.
Second memory is the log₁₀ ratio of the weight on a new squared-gradient
observation, `1 − β₂` or `1 − α`, to its fixed value; lower means longer
memory. SGD has no second-moment action. All four fixed baselines use zero
weight decay, so the weight-decay panel uses absolute log₁₀ coefficients
(with exact zero represented as −20), not a ratio to fixed. In the jump
figure, differences of log settings are log ratios.

The cosine bins describe an association, not a controlled intervention.
Other inputs and the optimizer state can change along with cosine, and
the intervals do not quantify generalization to new datasets.
