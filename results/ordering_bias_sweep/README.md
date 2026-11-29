# Ordering dose and measured gradient noise

This MNIST experiment varies one ordering parameter while keeping the episode's
training multiset, classifier initialization, and test data fixed. It measures
the gain in final test accuracy from using a trained controller rather than
tuned cosine learning rates or tuned constant settings.

## Results

The warm policy's advantage did **not** rise steadily with noise. At full
class sorting, warm SGD, Adam, and AdamW beat extreme-tuned cosine; RMSprop
did not. The strongest point should not be read as an overall accuracy win:
absolute warm-policy accuracy was 26.3%, 42.6%, 42.7%, and 25.0%, respectively.

| Warm policy | vs regular cosine (pp) | vs extreme cosine (pp) | vs regular fixed (pp) | vs extreme fixed (pp) |
|---|---:|---:|---:|---:|
| SGD | −1.99 → +21.49 | +0.89 → +16.28 | −0.81 → +16.16 | +2.50 → +16.16 |
| Adam | −1.74 → +32.23 | +1.31 → +7.05 | +0.13 → +28.65 | +2.38 → +29.96 |
| AdamW | −1.67 → +32.27 | +1.35 → +6.70 | +0.21 → +28.69 | +2.46 → +30.00 |
| RMSprop | −2.21 → +14.83 | +0.92 → −0.10 | −1.33 → +13.44 | +1.43 → +2.14 |

Arrows show shuffled → fully class-sorted. At 56 reserved slots, warm
Adam, AdamW, and RMSprop each trailed extreme-tuned cosine by about 9–11 pp;
warm SGD led by 5.01 pp. At 64 slots, warm SGD's edge over extreme-tuned
cosine was +16.28 pp (95% CI [13.03, 19.51]); its gain increased by
15.39 pp from shuffled (95% CI [12.13, 18.66]). Regular-tuned SGD cosine
failed on ten class-sorted seeds, accounting for the only failures in the
sweep. Cold-start Adam and AdamW still trailed extreme-tuned cosine at
full sorting (−12.59 and −13.70 pp).

At the shared 100-step model state, the gradient variance rose from 0.66 to
16.44 and consecutive-batch cosine from 0.227 to 0.930. That second increase
reflects stronger within-block alignment (0.227 → 0.978), despite poorer
alignment across class switches (0.229 → −0.084).

## Design

- Each episode uses 200 batches of 64; exactly 1,280 examples are drawn with
  replacement per digit. One seeded digit permutation defines ten consecutive
  20-batch blocks. In each batch we reserve `q` slots for the block's target
  digit and fill the remaining slots from the shuffled remainder of the same
  bag (which can include the target digit). We vary only `q ∈ {0, 8, 16, 24,
  32, 44, 56, 64}`. The endpoints exactly reproduce the existing shuffled
  and single-digit class-sorted streams for a given seed.
- All four optimizers see the same 20 new episode seeds at every dose.
  Each trained-policy variant uses five existing checkpoints (seeds 338–342)
  without updating the controller. We score the final classifier on the full
  official 10,000-image MNIST test set. Failed episodes are retained and scored
  as zero accuracy for all methods; the episode file keeps the engine's raw
  accuracy alongside the failure flag.
- All baselines run fresh on those paired episodes. Both cosine and fixed
  configurations come from two existing searches (regular development and
  extreme development). No method is selected or retuned on these doses.

| Method | Source |
|---|---|
| Warm extreme policy | [Extreme warm-start checkpoints](../extreme_warm_start), initialized from the extreme-tuned fixed configuration |
| Cold extreme policy | [Extreme retraining](../extreme_retrained) and [additional checkpoints](../extreme_retrained_five_seeds) |
| Regular / extreme cosine | [Regular selections](../prospective_schedules/selected) / [extreme selections](../extreme_baselines/selected) |
| Regular / extreme fixed | [Regular tuning](../optimizer_families) / [extreme tuning](../extreme_retrained) |

### Gradient measurements

For each seed and dose, measure the 200 raw mean cross-entropy minibatch
gradients at **one frozen classifier setting**, not on any policy's trajectory.
The main setting is after 100 vanilla SGD steps (learning rate 0.1; no momentum
or weight decay) on an independent shuffled bag. The classifier starts from the
paired episode initialization; the warmup bag's seed is the episode seed plus
10,000,000. The initial classifier is a second reference. Both are identical
across optimizers and doses within an episode seed.

- **Gradient variance:** the trace of the sample covariance,
  `sum_t ||g_t − ḡ||² / 199`, with each batch contributing equally.
- **Consecutive-batch gradient cosine:** the mean of the 199 adjacent cosines.
  The 190 within-block pairs and the nine block-boundary pairs are also
  summarized separately.
- **Mean batch label KL:** empirical label-distribution KL from uniform,
  averaged over all batches. Finite shuffled batches have nonzero empirical KL.

Higher variance can coexist with higher consecutive cosine: class blocks can
produce large, persistent shifts in the batch-gradient mean, then abruptly
change direction at a class boundary. Both measurements are properties of
these ordered batches at a common model state; they are not per-update noise
measurements on the learning trajectories. The experiment intervenes on
ordering, not on variance independent of class persistence, label skew, or the
composition of the final batches. It is evidence on this class-block family,
not on arbitrary noise processes or frontier training.

### Pairing and outputs

For each dose and comparator, compute policy minus baseline accuracy on the
same episode, then average across episode and policy seeds. Pointwise 95%
percentile intervals use 10,000 bootstrap draws, resampling the crossed
episode and policy seed axes independently. Each draw uses the same sampled
axes at every dose and for both baseline regimes. Noise intervals resample
episode seeds only. The endpoint contrast applies the same bootstrap to the
change in gain from the shuffled to the class-sorted stream.

- [Cosine figure](policy_gain_vs_cosine.pdf) and [fixed figure](policy_gain_vs_fixed.pdf):
  warm policy gain versus variance and cosine, with both tuning regimes.
  Points are connected in increasing quota order; bars are vertical pointwise
  95% intervals, and x positions are mean noise at the shared 100-step state.
- [Paired gains](paired_gains.csv), [endpoint contrasts](endpoint_contrasts.csv),
  [absolute accuracies and failures](accuracy_summary.csv), [noise summaries](noise_summary.csv).
- [Episode results](evaluation.csv), [episode gradient measurements](gradient_noise.csv),
  and [run metadata](design.json).

### Reproduce on CPU

Use an unused output directory; the scripts refuse to overwrite prior outputs.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
out=/path/to/new-output
.venv/bin/python experiments/extreme_orderings/ordering_bias_sweep.py --out "$out" --workers 8
.venv/bin/python experiments/extreme_orderings/analyze_ordering_bias_sweep.py --out "$out"
```

Add `--smoke` to the first command for a separate small run. The focused stream
and gradient checks are in [the sweep tests](../../experiments/extreme_orderings/test_ordering_bias_sweep.py).
