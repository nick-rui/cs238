# Table and figure number audit

## Current figures and tables

### Generated-suite intervals moved into Table 3

The lower panel of `tab:extreme` now holds the eight paired comparisons that
previously appeared in Results prose. Source: `results/extreme_generated/comparisons.csv`,
filter `subset=all`, families SGD, Adam, AdamW, and RMSprop, and comparisons
`warm_extreme-fixed_extreme` and `warm_extreme-cosine_extreme`.
Each displayed difference and interval endpoint is the corresponding
`mean_difference`, `ci_low`, or `ci_high`, rounded to two decimals, with no
unit conversion. Values are percentage points. These saved paired bootstrap
intervals resample policy seeds, episode seeds, and generated orderings.
The upper accuracy panel remains numerically unchanged. The main Results
and Discussion include concise quantitative anchors alongside the appendix
tables.

| Optimizer | Policy minus constants | Policy minus cosine |
|---|---|---|
| SGD | +6.17 [4.69, 7.72] | -0.37 [-1.28, 0.49] |
| Adam | +5.65 [4.52, 6.84] | -1.14 [-2.09, -0.19] |
| AdamW | +5.66 [4.56, 6.88] | -1.17 [-2.13, -0.28] |
| RMSprop | +2.69 [0.94, 4.50] | -1.93 [-4.10, 0.04] |

### Existing figures and tables

The method diagram is Figure 1 (`fig:method`). It contains no empirical
results; its action cadence and optimizer families come from the method
description. Figure 2 (`fig:severity`) shows the Extreme warm policy minus
Extreme cosine. Both sweep plots use the same saved data and offset series horizontally for legibility. The appendix plot is
`fig:dose_full` in `figures/dose_full.tex`.
After the rubric revision described below, the body holds Figures 1 to 3 and
Tables 1 to 3: a glossary of policies and comparators (`tab:glossary`, no results),
`tab:causal`, and `tab:extreme`. Figure 3 is the momentum plot (`fig:momentum`). The
quadratic plot (`fig:quadratic`) and the two summary tables (`tab:recurrent`,
`tab:switch_summary`) are in the appendix beside their detailed tables.
Table labels, rather than historical roman table numbers below, identify the
tables: `tab:causal` and `tab:extreme` remain in the body;
`tab:main` and `tab:ci` are in Appendix C (Secondary results).

The note under `tab:main` explains identical Adam/AdamW constant columns.
`results/optimizer_families/Adam_baseline.json` and `AdamW_baseline.json`
select identical LR and betas with zero weight decay. In
`experiments/optimizer_families/family_engine.py`, `Memory.update` uses
the same moment and bias-correction updates for both families; their only
differences are coupled versus decoupled weight decay, which vanish at zero.
The saved regular and extreme `summary.csv` fixed-accuracy columns agree
for Adam and AdamW. This does not imply identical learned-policy rows.

The left panel originally showed the Extreme warm policy minus Regular
cosine. The data below are from `results/extreme_generated/severity_bins.csv`,
rows with `family=SGD` and `comparison=warm_extreme-cosine_regular`,
bins 1–5. The appendix retains this comparison, but Figure 2 no longer
plots it.

| Bin | Mean (pp) | CI low | CI high |
|---|---:|---:|---:|
| 1 | -2.785877084120726 | -5.335882022136297 | -0.8021161455374506 |
| 2 | -0.7736489336665083 | -3.0762373101420515 | 1.3702961667281823 |
| 3 | 3.5403100907802583 | 0.3124422898888589 | 7.165077371820803 |
| 4 | 10.502670066058636 | 6.690205437727273 | 14.680347589179867 |
| 5 | 22.608420135080813 | 17.982656183727087 | 27.493967839162796 |

The abstract reports quantitative headlines for regular SGD (+1.25 pp vs constants, +0.68 pp vs cosine, -1.06 pp under cross-order scramble), generated orderings (+2.7 to +6.2 pp vs extreme constants, -0.4 to -1.9 pp vs extreme cosine, -2.6 pp vs RMSprop warmup-cosine), and CIFAR-10 (-1.0 to -5.6 pp). The left panel's five policy seeds and
five episode seeds per ordering are the existing generated-suite protocol.
The relocated tables and all other numerical results retain their sources below.

## Round 1 revision (2026-12-03)

No experiment was rerun and no saved result changed. Every number added to the
body or appendix, or corrected against committed CSV/JSON records, is traced below:

| Statement / Cell | Value | Committed source |
|---|---|---|
| RMSprop dev-selected extreme schedule | `warmup_cosine` (dev score `-0.0878` vs cosine `-0.0325`) | `results/extreme_baselines/selected/RMSprop.json` |
| RMSprop `warmup_cosine` generated accuracy | `88.15%` (`88.1508%`) | `results/extreme_generated/summary.csv` (`RMSprop,all,warmup_cosine_extreme`) |
| RMSprop Extreme warm policy minus `warmup_cosine` | `-2.63 [-4.71, -0.72] pp` (0/5 seeds) | `results/extreme_generated/comparisons.csv` (`RMSprop,all,warm_extreme-warmup_cosine_extreme`) |
| Open-loop Extreme cosine minus Extreme constants on generated orderings | `+6.54, +6.79, +6.83, +4.62 pp` (SGD, Adam, AdamW, RMSprop) | `results/extreme_generated/comparisons.csv` (`cosine_extreme-fixed_extreme`) |
| Exploratory generated-suite win rate vs Extreme cosine | `56–60%` across 200 orderings | `results/extreme_generated/structure_breakdown.csv` |
| Exploratory recovery breakdown vs Extreme cosine | `+1.7 to +5.4 pp` (1–20 recovery batches) vs `-6.9 to -14.3 pp` (34 no-recovery orderings) | `results/extreme_generated/structure_breakdown.csv` |
| `tab:ci` Regular clean-test 95% CIs (Adam, AdamW) | `Adam: -1.27 [-1.90, -0.68]`; `AdamW: -1.23 [-1.93, -0.51]` | `results/paired_bootstrap_extended/bootstrap.csv` (`policy_vs_fixed`, `regular`, `clean_test`, `biased_mean`) |
| Appendix C.4 rounding corrections | SGD constant-memory minus full control `-0.60 pp` (`-0.6049`); Adam LR-only loss `1.05 pp` (`-1.0546`) | `results/paired_bootstrap_extended/bootstrap.csv` |
| Table 3 caption Adam/AdamW WD detail | Extreme constants agree to `0.0004 pp` (AdamW WD `1e-4`); Extreme cosine Adam WD `1e-4` | `results/extreme_baselines/selected/Adam*.json`, `results/extreme_generated/summary.csv` |
| Appendix D.1 noisy-quadratic matched Monte Carlo optimal loss | `0.01020962` vs seeds 338–339 (`0.01015878`, `0.01015156`) | `results/noisy_quadratic/summary.json` (`optimal_final_loss_mc`), `per_seed.csv` |
| Section 6 SGD simulator vs PyTorch failure cutoff | `-2.38 pp` extreme (`21 vs 0` failures from `probe_loss >= 100` vs finite-loss check); `0.00 pp` on Extreme constants | `experiments/recovery_study/engine.py`, `results/extreme_baselines/` |

## Round 2 revision (2026-12-03)

No experiment was rerun and no saved result changed. Every number added or corrected in Round 2 is traced below:

| Statement / Cell | Value | Committed source |
|---|---|---|
| Table 3 caption RMSprop `warmup_cosine` hand-designed accuracy | `72.38%` | `results/extreme_baselines/README.md` (`Warmup-cosine, extreme-tuned`, RMSprop biased) |
| Section 5.2 untrained defaults vs Extreme constants on generated orderings | SGD `77.59%` vs `76.99%`; RMSprop `83.83%` vs `82.83%` | `results/extreme_generated/summary.csv` (`untrained_cold` vs `fixed_extreme`, `subset=all`) |
| Section 5.4 post-switch mean SGD memory cosine (lag `-1` to `0`) | `+0.193` to `-0.090` | `results/policy_action_analysis/summary.json` (`SGD.mean_at_lag.biased.{−1,0}.memory_cosine`) |
| Section 5.4 positive-to-negative memory-cosine flip jumps | SGD `+12.39 [4.43, 19.46] pp`; adaptive `<= 2.42 pp` (Adam `+2.12`, AdamW `+2.42`, RMSprop `+1.12`) | `results/policy_action_analysis/summary.json` (`paired_jump_on_positive_to_negative_memory_cosine.first_memory_pp`) |
| Appendix D.1 noisy-quadratic seed 338–339 losses (fixed transcription) | `0.01015878`, `0.01015156` | `results/noisy_quadratic/per_seed.csv` |

## Round 3 revision (2026-12-03)

No experiment was rerun and no saved result changed. Every number added or refined in Round 3 is traced below:

| Statement / Cell | Value | Committed source |
|---|---|---|
| Section 5.1 Reactive rule RMSprop change | `< 0.01 pp` (`+0.00 [-0.00, +0.01] pp`) | `results/reactive_rule/README.md` |
| Table 3 lower panel policy-seed win counts (generated) | `5/5, 5/5, 5/5, 4/5` vs Extreme constants; `1/5, 0/5, 0/5, 2/5` vs Extreme cosine | `results/extreme_generated/comparisons.csv` (`subset=all`, `seed_wins` / `policy_seeds`) |
| Section 6 & Appendix B grid-edge baseline settings | SGD Regular constants/Regular cosine/Extreme cosine LR `0.3`; Adam/AdamW Regular cosine LR `0.03`; adaptive Regular cosine `second_decay=0.9`; RMSprop Extreme constants LR `0.0001` & `alpha=0.9999` | `results/extreme_baselines/selected/*.json`, `results/optimizer_families/*_baseline.json`, `results/recovery_study/baseline_configs.json` |
| Appendix C.3 fraction of generated orderings beating Extreme constants | `88.5 to 99.0%` (`0.885, 0.935, 0.935, 0.99`) | `results/extreme_generated/comparisons.csv` (`warm_extreme-fixed_extreme`, `frac_orderings_positive`) |
| Appendix B Eq. (4) dev split sizes & clamp | `L_{dev,final}` on 2,000 dev images; trajectory term on first 1,000 dev images; `max(., 1e-8)` | `experiments/recovery_study/engine.py`, `experiments/recovery_study/study.py`, `experiments/optimizer_families/family_engine.py` |

## Rubric revision (2026-12-01)

The body was rewritten against the course rubric. No experiment was rerun and
no saved result changed. Every number that was added to the body, moved into
it from the appendix, or corrected is listed here with its committed source.

**`tab:causal` (Table 2 in the PDF).** New first row, policy minus tuned constants, and
seed wins in every cell.

| Cell | Value | Source |
|---|---|---|
| Tuned constants, SGD / Adam / AdamW / RMSprop | +1.25 [0.77, 1.75] (5/5); -1.20 [-1.81, -0.63] (0/5); -1.16 [-1.85, -0.47] (0/5); +0.20 [0.10, 0.31] (5/5) | `results/paired_bootstrap/bootstrap.csv`, rows `policy_vs_fixed`, `regular`, `biased_mean`: `mean_diff_pp`, `ci_low_pp`, `ci_high_pp`, `seeds_beating` |
| Development-mean schedule, seed wins | 5/5, 2/5, 3/5, 3/5 | `results/prospective_schedules/comparisons.csv`, `regular`, `policy (saved, 5 seeds)` vs `dev-mean schedule (5 seeds)`, `biased`: `seeds_beating` |
| Tuned cosine schedule, seed wins | 5/5, 0/5, 0/5, 0/5 | same file, `cosine schedule`, `biased` |
| Scrambled feedback, seed wins | 5/5, 2/5, 2/5, 5/5 | `results/paired_bootstrap_extended/bootstrap.csv`, `real_vs_scrambled_cross`, `regular`, `official`, `biased_mean` |
| Scrambled feedback, RMSprop CI upper bound | 0.16 (was printed as 0.17) | same row: `ci_high_pp` = 0.1645 |
| Same-order scramble, all four families | means, CI endpoints, and wins in Table 2 | `results/paired_bootstrap_extended/bootstrap.csv`, `real_vs_scrambled_same_order`, `regular`, `official`, `biased_mean` |

**Figure 2, left panel (`figures/severity.tex`).** The plot retains only
the SGD Extreme warm policy minus Extreme cosine. The report exporter copies
bins 1–5 from `results/extreme_generated/severity_bins.csv` with `family=SGD`
and `comparison=warm_extreme-cosine_extreme` to `figures/severity_sgd.csv`.

| Bin | Mean (pp) | CI low | CI high |
|---|---:|---:|---:|
| 1 | -1.743107639826261 | -4.083541336349953 | 0.022127692210368557 |
| 2 | -1.4000390884352893 | -3.126432702817568 | -0.0009139167099464782 |
| 3 | -0.9769400298595429 | -2.545824371352792 | 0.4128116461634633 |
| 4 | -0.9689799755811691 | -2.167382020652294 | 0.1520721092820166 |
| 5 | 3.2179198056459426 | 0.9118487117439509 | 5.837956535033881 |

Both sweep plots now label every tested quota (0, 8, 16, 24, 32, 44, 56, 64);
their data are unchanged.

**Body prose.**

| Statement | Source |
|---|---|
| Constants reach 88.36 / 91.50 / 91.50 / 92.37% on regular biased orderings | `tab:main`, Regular biased, Fixed |
| Same-ordering-type scrambling costs 0.04 pp [-0.10, 0.19] | `results/scrambled_feedback/README.md`, Real minus same order, SGD (five seeds, 4/5) |
| SGD policy beats dev-mean and cosine schedules by 3.6 and 4.0 pp on the extreme suite, 5/5 | `results/prospective_schedules/README.md`, extreme table |
| Regular-trained warm policies beat constants by 2.51, 1.18, 1.15, 0.26 pp | Additional results, warm starts (unchanged text) |
| Warm minus extreme-retuned constants and cosine on generated orderings, with CIs | Additional results, extreme-training comparisons (unchanged text) |
| Warm starts add 2.1 to 3.4 pp over cold policies for SGD, Adam, AdamW | differences of `results/extreme_generated/summary.csv` means: 2.12, 3.34, 3.38 |
| Warm starts add 2.3 to 5.8 pp on hand-designed orderings; cold RMSprop is better there | differences of `tab:extreme` left half: 2.33, 5.25, 5.77; RMSprop 72.98 cold vs 71.65 warm |
| PyTorch SGD scores the SGD constants 0.42 pp higher on regular orderings than the batched implementation | Secondary results, SGD implementation comparison (unchanged text) |
| Figure 3 (`figures/momentum_block.pdf`) | regenerated by `scripts/plot_momentum.py` with new legend labels and margin; plotted quantiles equal the committed `results/figures/momentum_summary.csv` (maximum absolute difference 0) |
| Warm policies beat extreme-retuned cosine by 1.4 to 7.5 pp on hand-designed orderings | Additional results: +7.54, +1.77, +2.21, +1.37 |
| Trails extreme-retuned cosine by 1.0 to 1.7 pp in the four mildest quintiles; leads by 3.2 [0.9, 5.8] in the most severe | table above |
| Lead of 22.6 pp over regular-tuned cosine in the most severe quintile | left-panel table above, bin 5 |
| Policies lead extreme-retuned cosine by 0.5 to 1.3 pp for q <= 24 (RMSprop CIs include zero); adaptive families trail by about 10 pp at q = 56 | `figures/dose_*.csv`: q <= 24 gains 0.49 to 1.35; q = 56 gains -10.16 (Adam), -9.48 (AdamW), -10.78 (RMSprop) |
| Policies trail regular-tuned cosine by 1.7 to 2.9 pp for q <= 24 | `tab:dose_warm_extreme`, R cosine column, q = 0 to 24: -1.67 to -2.90 across the four optimizers |
| Three of four mild-quintile CIs against extreme-retuned cosine include zero | second-series table above: bins 1, 3, 4 include zero; bin 2 is [-3.13, -0.001] |
| On hand-designed orderings, SGD and RMSprop gains over constants are not detectable when orderings are resampled; nor is any warm-minus-cosine difference | `results/extreme_generated/seven_original_comparisons.csv`: `warm_extreme-fixed_extreme` CIs [-2.21, 18.52] (SGD), [-0.04, 3.36] (RMSprop); all four `warm_extreme-cosine_extreme` CIs include zero |
| CIFAR-10 biased losses of 3.07, 5.56, 4.71, 0.98 pp | Secondary results, transfer (unchanged text) |
| Reactive rule never triggers for SGD, Adam, AdamW and changes RMSprop accuracy by less than 0.01 pp | `results/reactive_rule/README.md`, regular suite: selected rule is never-fires for three families; RMSprop rule minus fixed (same engine) is +0.00 [-0.00, +0.01] |
| Failed episodes keep their stored accuracy; the sweep scores them zero | Experimental details, statistics paragraph; ordering-bias sweep appendix (both unchanged text) |
| Before a switch, SGD momentum is about 0.19 lower than in the matched shuffled episode | `results/policy_action_analysis/summary.json`, SGD `mean_at_lag`, `first_memory_pp`: biased -29.1 and -27.9 at lags -2 and -1; matched shuffled -9.1 and -8.8 (also `tab:switch_lags_SGD`) |
| Momentum rises by 0.082 [0.049, 0.118] at the first decision after a switch; adaptive changes at most 0.019 | `tab:switch_summary`, Memory column, divided by 100 |
| Mean development return by update (SGD 2.31 to 2.80, Adam 2.63 to 2.96, AdamW 2.63 to 2.97, RMSprop 3.02 to 3.47); selected checkpoints at updates 300 to 500 | mean of `return_value` in each policy's `development.csv` at updates 0 and 500, averaged over seeds 338 to 342 (`results/recovery_study/`, `results/optimizer_families/`, `results/additional_seeds/training/`); `update` stored in each `best.pt` |
| At q = 64 the SGD policy reaches 26.3% and extreme-retuned cosine 10.0% | `tab:dose_warm_extreme`, SGD, q = 64: accuracy 26.28, E cosine difference 16.28 |
| Regular-trained Adam and AdamW lose to constants by 17.3 and 14.3 pp on the extreme suite | `tab:ci`, Frozen extreme |
| CIFAR-10 losses of 1.0 to 5.6 pp; held-out-type gains of 1.1 to 9.3 pp | Additional results, transfer (unchanged text); protocol in `results/cifar10/README.md` |
| Recurrent SGD +1.6 pp, RMSprop -1.0 pp on extreme orderings | `tab:recurrent` |
| Quadratic gap closed: 57 to 104%, mean 90% | `tab:quadratic_seeds`, Gap closed: 103.26, 103.78, 93.32, 93.33, 56.60 (mean 90.06) |
| LR-only SGD 89.52 vs full control 89.44%; no gradient observations 89.50% | Additional results, ablations (unchanged text) |
| Policy has 211 parameters for SGD; one policy costs 4,000 training episodes | Recurrent-policy appendix; Method details |
| Failure rule: loss non-finite or at least 100; log difference set to -10; 1e-8 inside logarithms | `experiments/recovery_study/engine.py` (reward block) and `experiments/optimizer_families/family_engine.py` |

The CIFAR-10 wording changed because the earlier text said policies were
"transferred without retuning". The saved run trains new policies and tunes new
constants on CIFAR-10 with the MNIST action ranges and protocol, so the body now
says that.

## Historical table audit

All line numbers below refer to the preparatory digest
`/home/ubuntu/final_report_digest.md` (Step 1), not to the LaTeX file.
The relevant source lines are quoted verbatim below so this audit remains
useful without that machine-local file. Pinned source commits are in README.md.
No table cell is calculated by subtracting already-rounded means.

## Table I: all 36 numerical cells

Columns are regular shuffled fixed, policy mean ± sample SD; regular biased
fixed, policy mean ± SD; frozen extreme biased fixed, policy mean ± SD.
All numbers are accuracy percentages.

| Row | Shuffled fixed / mean / SD | Regular biased fixed / mean / SD | Extreme biased fixed / mean / SD | Digest lines |
|---|---|---|---|---|
| SGD | 92.27 / 92.48 / 0.42 | 88.36 / 89.61 / 0.51 | 47.55 / 51.66 / 1.23 | 768, 772 |
| Adam | 92.63 / 92.72 / 0.23 | 91.50 / 90.31 / 0.66 | 63.36 / 46.05 / 10.02 | 769, 773 |
| AdamW | 92.63 / 92.67 / 0.38 | 91.50 / 90.34 / 0.80 | 63.36 / 49.04 / 10.77 | 770, 774 |
| RMSprop | 93.19 / 93.56 / 0.12 | 92.37 / 92.57 / 0.07 | 67.00 / 67.56 / 0.92 | 771, 775 |

Repository source: PR #4,
`results/additional_seeds/RESULTS.md`, five-policy-seed results table
at commit `4e24b070613967eaf1b8e47d93ac25c20c560116`.
Underlying detailed records: `summary.csv` and `policy_seed_summary.csv`
in the same directory.

Caption numerals: five policy seeds 338–342 (digest lines 759–760);
20 paired episode seeds (test-seed ranges at digest line 64, with the explicit
20-seed evaluation protocol at line 41); nine regular and seven extreme
biased types (lines 762–763). SD is sample SD across episode-averaged policy seeds,
not a CI.

## Table II: all 24 numerical cells

Each entry is mean delta / lower bound / upper bound, in percentage points.
Bounds are the reported marginal 95% hierarchical paired bootstrap CI.

| Row | Regular biased delta / lower / upper | Frozen extreme biased delta / lower / upper | Digest lines |
|---|---|---|---|
| SGD | 1.246 / 0.770 / 1.752 | 4.106 / 2.679 / 5.421 | 1201, 1213 |
| Adam | -1.199 / -1.810 / -0.625 | -17.309 / -25.454 / -9.810 | 1204, 1216 |
| AdamW | -1.161 / -1.847 / -0.471 | -14.323 / -23.379 / -6.619 | 1207, 1219 |
| RMSprop | 0.202 / 0.096 / 0.306 | 0.563 / -0.320 / 1.242 | 1210, 1222 |

Repository source: PR #6, `results/paired_bootstrap/README.md`,
Key results table, at `80fb3ad7d2e38bce16918720a3843a83eb16cb05`.
Underlying exact intervals: `results/paired_bootstrap/bootstrap.csv`,
comparison `policy_vs_fixed`, condition `biased_mean`.
The caption's five seeds and 95% interval level are documented by digest
lines 1138, 1141, and 1178–1183. These are not the later #9/#10/#11 treatments.

## Table III: all 8 numerical cells

All numbers are accuracy percentages over all ten regular orders.
No confidence intervals are reported for this table.

| Variant | SGD | Digest line | Adam | Digest line |
|---|---|---|---|---|
| Full policy | 89.44 | 1294 | 90.87 | 1297 |
| LR only, start-held | 89.52 | 1295 | 89.82 | 1298 |
| LR + WD, start-held memory | 88.83 | 1296 | 89.99 | 1299 |
| No gradient features | 89.50 | 614 | 89.70 | 619 |

Start-held source: PR #7, `results/ablations_start_values/summary.md`,
at `601913154463fb61ba11760df706164b1002fc78`.
No-gradient-feature source: PR #3, `results/ablations/summary.md`,
at `05e17f4e40c4e3af8e3d62ce163342f80c9ac48c`.
The latter removes only gradient norm and the two cosine features, not
loss feedback. Two policy seeds and 20 episode seeds per ordering are
specified in the source note at digest line 1301.
The three removed gradient features are enumerated in the PR #3 description
and the method at digest line 57.

## Figure 2: all 20 bar values (pp)

Optimizer order is SGD, Adam, AdamW, RMSprop.

| Series | Bar values | Digest source lines | Repository source |
|---|---|---|---|
| Frozen regular biased | 1.246, -1.199, -1.161, 0.202 | 1201, 1204, 1207, 1210 | #6 `results/paired_bootstrap/README.md` |
| Warm regular biased | 2.51, 1.18, 1.15, 0.26 | 1945, 1948, 1951, 1954 | #10 PR summary, independently in `results/warm_start/summary.csv` (fraction × 100, rounded to two decimals) |
| Extreme retrained | 6.17, 3.31, 3.22, 2.75 | 1824–1827 | #9 PR summary and `results/extreme_retrained_five_seeds/RESULTS.md` |
| Held-out types | 0.39, 7.06, 6.76, 1.64 | 2117–2120 | #11 `results/extreme_held_out/README.md` |
| Fashion-MNIST | 1.65, 0.39, -0.26, 0.21 | 1345–1348 | #8 PR summary and `results/fashion_mnist/optimizer_families/aggregates.csv` |

Warm and frozen use the regular nine-biased mean; extreme retrained uses
seven biased types versus extreme-retuned fixed; held-out uses all eight
types versus fold-retuned fixed; Fashion uses all ten regular types.
Series do not share one test distribution or comparator. No CI/error bar
is implied by the plot. In particular Fashion AdamW's rounded displayed
means differ by -0.25, but its stored unrounded paired delta rounds to -0.26.

Figure 1 is the unchanged original `reports/project_update/momentum_block.pdf`.
Its caption (20 episode seeds × two policy seeds, median/IQR, middle 50%)
comes from `reports/project_update/main.tex` and digest line 51.

## Quoted digest source rows

```text
768: | Regular | SGD | 92.48 ± 0.42 | 92.27 | 3 | 89.61 ± 0.51 | 88.36 | 5 |
769: | Regular | Adam | 92.72 ± 0.23 | 92.63 | 4 | 90.31 ± 0.66 | 91.50 | 0 |
770: | Regular | AdamW | 92.67 ± 0.38 | 92.63 | 2 | 90.34 ± 0.80 | 91.50 | 0 |
771: | Regular | RMSprop | 93.56 ± 0.12 | 93.19 | 5 | 92.57 ± 0.07 | 92.37 | 5 |
772: | Extreme | SGD | 92.55 ± 0.49 | 92.03 | 4 | 51.66 ± 1.23 | 47.55 | 5 |
773: | Extreme | Adam | 92.81 ± 0.27 | 92.26 | 5 | 46.05 ± 10.02 | 63.36 | 0 |
774: | Extreme | AdamW | 92.76 ± 0.39 | 92.26 | 5 | 49.04 ± 10.77 | 63.36 | 0 |
775: | Extreme | RMSprop | 93.64 ± 0.14 | 93.37 | 5 | 67.56 ± 0.92 | 67.00 | 4 |
1201: | policy_vs_fixed | regular | SGD | +1.246 [+0.770, +1.752] | +0.214 [-0.224, +0.671] |
1204: | policy_vs_fixed | regular | Adam | -1.199 [-1.810, -0.625] | +0.088 [-0.320, +0.520] |
1207: | policy_vs_fixed | regular | AdamW | -1.161 [-1.847, -0.471] | +0.039 [-0.426, +0.534] |
1210: | policy_vs_fixed | regular | RMSprop | +0.202 [+0.096, +0.306] | +0.367 [+0.200, +0.523] |
1213: | policy_vs_fixed | extreme | SGD | +4.106 [+2.679, +5.421] | +0.519 [-0.013, +1.067] |
1216: | policy_vs_fixed | extreme | Adam | -17.309 [-25.454, -9.810] | +0.548 [+0.162, +0.945] |
1219: | policy_vs_fixed | extreme | AdamW | -14.323 [-23.379, -6.619] | +0.491 [+0.061, +0.949] |
1222: | policy_vs_fixed | extreme | RMSprop | +0.563 [-0.320, +1.242] | +0.272 [+0.109, +0.421] |
1294: | SGD | gradient | 0.3450 | 89.44 | -0.3714 | 0/400 | +0.0000 | +0.00 | +0.0000 | — | — | — |
1295: | SGD | lr_only | 0.3471 | 89.52 | -0.3475 | 0/400 | +0.0021 | +0.08 | +0.0239 | -0.0200 | +0.66 | +0.0093 |
1296: | SGD | fixed_memory | 0.3648 | 88.83 | -0.3336 | 0/400 | +0.0198 | -0.60 | +0.0378 | -0.0041 | +0.16 | +0.0097 |
1297: | Adam | gradient | 0.3027 | 90.87 | -0.5880 | 0/400 | +0.0000 | +0.00 | +0.0000 | — | — | — |
1298: | Adam | lr_only | 0.3487 | 89.82 | -0.4482 | 0/400 | +0.0459 | -1.05 | +0.1398 | +0.1112 | -2.94 | +0.2296 |
1299: | Adam | fixed_memory | 0.3378 | 89.99 | -0.5113 | 0/400 | +0.0351 | -0.88 | +0.0766 | +0.0977 | -2.69 | +0.1928 |
614: | SGD | no_feedback | 0.3432 | 89.50 | -0.3661 | 0/400 | -0.0018 | +0.06 | +0.0053 |
619: | Adam | no_feedback | 0.3454 | 89.70 | -0.4950 | 0/400 | +0.0426 | -1.17 | +0.0930 |
1345: | SGD | 73.89 | 75.54 | **+1.65** | 2/2 | +0.68 |
1346: | Adam | 77.33 | 77.72 | +0.39 | 2/2 | −0.75 |
1347: | AdamW | 77.81 | 77.56 | −0.26 | 0/2 | −0.91 |
1348: | RMSprop | 78.30 | 78.51 | +0.21 | 2/2 | +0.21 |
1824: | SGD | 67.48 ± 1.86 | +6.17 pp | 5/5 · 5/5 · 5/5 |
1825: | Adam | 69.22 ± 2.81 | +3.31 pp | 5/5 · 5/5 · 5/5 |
1826: | AdamW | 69.13 ± 3.47 | +3.22 pp | 5/5 · 4/5 · 5/5 |
1827: | RMSprop | 72.98 ± 1.05 | +2.75 pp | 5/5 · 5/5 · 5/5 |
1945: | SGD | Regular biased | 88.35 | 89.13 | 90.86 | +2.51 (5) | +1.77 (2) |
1948: | Adam | Regular biased | 91.51 | 90.69 | 92.69 | +1.18 (5) | +1.86 (2) |
1951: | AdamW | Regular biased | 91.51 | 90.51 | 92.66 | +1.15 (5) | +2.03 (2) |
1954: | RMSprop | Regular biased | 92.37 | 92.57 | 92.63 | +0.26 (5) | +0.05 (2) |
2117: | SGD | 65.15% | 56.69% | 53.15% | 64.76% | +0.39 ± 0.37 |
2118: | Adam | 75.26% | 58.96% | 66.98% | 68.19% | +7.06 ± 0.33 |
2119: | AdamW | 75.20% | 60.33% | 66.98% | 68.45% | +6.76 ± 0.33 |
2120: | RMSprop | 73.75% | 71.32% | 70.30% | 72.11% | +1.64 ± 0.27 |

```

## Sources for numbers added after the merge of PRs #14–#19

Numbers added in the "new results" revision come from these committed files. All are on `main`.

| Paper location | Source |
|---|---|
| Table II, clean-test column; clean-test sentence | `results/clean_test/README.md` |
| Table III, dev-mean schedule and tuned cosine rows; extreme schedule comparison (+3.6, +4.0) | `results/prospective_schedules/README.md` (regular and extreme tables) |
| Table III, scrambled-feedback row; same-order +0.04 | `results/scrambled_feedback/README.md` |
| Reactive rule never firing | `results/reactive_rule/README.md` |
| Ablation and warm-start CIs; five-seed retraining CIs; held-out SGD interval | `results/paired_bootstrap_extended/README.md` |
| Warm extreme policy vs extreme-retuned fixed (seven orderings) | `results/extreme_warm_start/README.md` |
| Table IV left half; warm/cold vs extreme cosine (seven orderings); cosine vs random | `results/extreme_baselines/README.md` (method means; P1, P2, E1) |
| Table IV right half; generated-suite differences, win shares, severity quintiles, replication | `results/extreme_generated/README.md` (method means, paired differences, severity, replication) |
| Warm-started held-out types (+1.99, +9.33, +7.66, +1.14) | `results/extreme_warm_start/README.md` (held-out section) |
| CIFAR-10 differences, LR-floor share | `results/cifar10/README.md` |
| SGD engine-replay offset (0.42, 2.38) | `results/prospective_schedules/README.md` (caveats) |

## New experiment plots and tables

Generated by `prepare_new_results.py` from committed records; no experiment is rerun.
Quadratic plot (`fig:quadratic`): each row below uses `results/noisy_quadratic/trajectories.csv`,
filter `step=t+1`, all five policy seeds. Learned/low/high are the mean/min/max of
`learned_lr`; optimal and constant are the shared `optimal_lr` and `constant_lr`.
The range is between policy-seed mean schedules, not a confidence interval.

| t | Learned | Low | High | Open loop | Constant |
|---|---|---|---|---|---|
| 0 | 0.07756270631289226 | 0.06960194613930071 | 0.08659671435816563 | 0.1 | 0.03407075366098383 |
| 1 | 0.07989690379872627 | 0.07187617064846563 | 0.08516704485555238 | 0.09090909090909091 | 0.03407075366098383 |
| 2 | 0.0697427701241395 | 0.06281234089692589 | 0.07577266988937481 | 0.08333333333333333 | 0.03407075366098383 |
| 3 | 0.06794273500181588 | 0.06056794935193466 | 0.07264323373237858 | 0.07692307692307693 | 0.03407075366098383 |
| 4 | 0.062291863588143315 | 0.055455737164265884 | 0.0670279414171091 | 0.07142857142857142 | 0.03407075366098383 |
| 5 | 0.059693825287831716 | 0.05276357494312833 | 0.06435027425595763 | 0.06666666666666667 | 0.03407075366098383 |
| 6 | 0.055965418123741985 | 0.049298561371870164 | 0.06048490088960534 | 0.0625 | 0.03407075366098383 |
| 7 | 0.05335048535234819 | 0.04674499827797263 | 0.0578427164173263 | 0.058823529411764705 | 0.03407075366098383 |
| 8 | 0.05055919246533449 | 0.04414373015242745 | 0.05489950800983934 | 0.05555555555555555 | 0.03407075366098383 |
| 9 | 0.04829429552246438 | 0.041935254652344156 | 0.052555498861693195 | 0.05263157894736842 | 0.03407075366098383 |
| 10 | 0.04600772290186796 | 0.039823447308208415 | 0.05014501176083286 | 0.05 | 0.03407075366098383 |
| 11 | 0.04405104537427178 | 0.03793634488465614 | 0.048083681470416195 | 0.047619047619047616 | 0.03407075366098383 |
| 12 | 0.04214715164289373 | 0.036227856853201956 | 0.04608387412099546 | 0.045454545454545456 | 0.03407075366098383 |
| 13 | 0.04045188682057414 | 0.03457474246761194 | 0.04426942856844107 | 0.043478260869565216 | 0.03407075366098383 |
| 14 | 0.038821445485064034 | 0.03309640949100867 | 0.042532751878752606 | 0.041666666666666664 | 0.03407075366098383 |
| 15 | 0.03732154483805061 | 0.03168933674623986 | 0.040929286656137265 | 0.04 | 0.03407075366098383 |
| 16 | 0.03591582490989822 | 0.030389333399853058 | 0.039407020088219724 | 0.038461538461538464 | 0.03407075366098383 |
| 17 | 0.03455519176104645 | 0.029170899441396614 | 0.03796180740073396 | 0.037037037037037035 | 0.03407075366098383 |
| 18 | 0.03336393093131847 | 0.028045575133091916 | 0.03664530092555651 | 0.03571428571428571 | 0.03407075366098383 |
| 19 | 0.03216136528380957 | 0.026964623091316753 | 0.03534942971600685 | 0.034482758620689655 | 0.03407075366098383 |
| 20 | 0.031079006669278895 | 0.02598423847257436 | 0.03416813372814431 | 0.03333333333333333 | 0.03407075366098383 |
| 21 | 0.030033258492676396 | 0.025035968868451164 | 0.03302252602270528 | 0.03225806451612903 | 0.03407075366098383 |
| 22 | 0.029061639724113776 | 0.024163732651686587 | 0.031956190374785365 | 0.03125 | 0.03407075366098383 |
| 23 | 0.02812467432831909 | 0.023317281641084264 | 0.030922987822577852 | 0.030303030303030304 | 0.03407075366098383 |
| 24 | 0.027243368744711914 | 0.022526030968037958 | 0.029949033829325344 | 0.029411764705882353 | 0.03407075366098383 |
| 25 | 0.02639808676967732 | 0.021774482268483553 | 0.029013464149556967 | 0.02857142857142857 | 0.03407075366098383 |
| 26 | 0.02556551575216872 | 0.0210303283633948 | 0.028093353056192427 | 0.027777777777777776 | 0.03407075366098383 |
| 27 | 0.02479173035335407 | 0.020359427093353588 | 0.02723578859013287 | 0.02702702702702703 | 0.03407075366098383 |
| 28 | 0.024037673196744436 | 0.019687109997903462 | 0.02639739475580427 | 0.02631578947368421 | 0.03407075366098383 |
| 29 | 0.023365877686956082 | 0.01910411312155702 | 0.02563961456053221 | 0.02564102564102564 | 0.03407075366098383 |
| 30 | 0.02268594474753627 | 0.018500332920211804 | 0.02488106362761755 | 0.025 | 0.03407075366098383 |
| 31 | 0.02204485512843348 | 0.017945957525398626 | 0.02416455405182205 | 0.024390243902439025 | 0.03407075366098383 |
| 32 | 0.02143471373037755 | 0.01742868244264173 | 0.023483918147576333 | 0.023809523809523808 | 0.03407075366098383 |
| 33 | 0.02085338234996925 | 0.016901240042443533 | 0.022821956658390263 | 0.023255813953488372 | 0.03407075366098383 |
| 34 | 0.02027204394535147 | 0.016414505444799943 | 0.022172167173266644 | 0.022727272727272728 | 0.03407075366098383 |
| 35 | 0.019734446019447204 | 0.015946580362424356 | 0.02156336548478066 | 0.022222222222222223 | 0.03407075366098383 |
| 36 | 0.01922762207204869 | 0.015492512161699779 | 0.02097513941453144 | 0.021739130434782608 | 0.03407075366098383 |
| 37 | 0.018687153138080247 | 0.015054297305596265 | 0.02038196108151169 | 0.02127659574468085 | 0.03407075366098383 |
| 38 | 0.01821358124202561 | 0.014641742825006077 | 0.0198403141766903 | 0.020833333333333332 | 0.03407075366098383 |
| 39 | 0.017738631708925822 | 0.01423847325713723 | 0.019301964646047054 | 0.02040816326530612 | 0.03407075366098383 |

Dose panel (`fig:severity`, right): `results/ordering_bias_sweep/paired_gains.csv`,
filter `policy=warm_extreme`, `baseline=cosine_extreme`. The columns below are
`family`, `quota`, `gain_pp`, `ci_low`, `ci_high`, copied without rounding.

| Family | q | Gain | CI low | CI high |
|---|---|---|---|---|
| SGD | 0 | 0.8863000869750977 | 0.7572973147034645 | 1.0043030127882957 |
| SGD | 8 | 0.7393001317977905 | 0.5684968933463097 | 0.9072020336985588 |
| SGD | 16 | 0.6746999025344849 | 0.4256967455148697 | 0.9118050053715706 |
| SGD | 24 | 0.5715000629425049 | 0.12879990786314008 | 1.0147104591131209 |
| SGD | 32 | 0.8191004991531372 | -0.10070955753326415 | 1.7335050255060196 |
| SGD | 44 | -2.120899796485901 | -4.482105070352555 | 0.10042468905448872 |
| SGD | 56 | 5.010200262069702 | 2.3229673422873023 | 7.707678002864121 |
| SGD | 64 | 16.278699934482574 | 13.034554857760668 | 19.513872609660027 |
| Adam | 0 | 1.3082997798919678 | 0.8019922375679016 | 1.8624095663428306 |
| Adam | 8 | 1.2464998364448547 | 0.7115974113345146 | 1.8492369204759593 |
| Adam | 16 | 1.1035993099212646 | 0.5328934520483019 | 1.7563496440649025 |
| Adam | 24 | 0.9572005867958069 | 0.2540755271911621 | 1.7544030472636223 |
| Adam | 32 | 0.8497008085250854 | -0.11742525547742841 | 1.900866323709487 |
| Adam | 44 | -1.400700330734253 | -4.306924621760845 | 1.4124067798256874 |
| Adam | 56 | -10.158700048923492 | -14.219263446331023 | -6.385887547582389 |
| Adam | 64 | 7.050900265574455 | 4.006645199283957 | 10.072761884331703 |
| AdamW | 0 | 1.3475999236106873 | 0.8853859335184098 | 1.788802494108677 |
| AdamW | 8 | 1.2908009886741638 | 0.8098012641072273 | 1.7732007652521133 |
| AdamW | 16 | 1.113300085067749 | 0.6042952969670295 | 1.625107692182064 |
| AdamW | 24 | 0.9362998604774475 | 0.29259538203477864 | 1.589599257707596 |
| AdamW | 32 | 0.7621998190879822 | -0.23614564836025234 | 1.703632196784019 |
| AdamW | 44 | -1.8123000860214233 | -5.61628527790308 | 1.1682376429438588 |
| AdamW | 56 | -9.483699440956116 | -15.92621645629406 | -3.2351924210786827 |
| AdamW | 64 | 6.69510044157505 | 3.765537812560797 | 9.485535417869686 |
| RMSprop | 0 | 0.9180000424385071 | -0.008106432855129214 | 1.823527610301971 |
| RMSprop | 8 | 0.7982000708580017 | -0.18911216855049132 | 1.7606073945760725 |
| RMSprop | 16 | 0.573100209236145 | -0.5215273037552833 | 1.6056055888533594 |
| RMSprop | 24 | 0.4925999045372009 | -0.7534253686666488 | 1.6455204516649244 |
| RMSprop | 32 | 0.41129976511001587 | -1.1475222274661063 | 1.8912234321236607 |
| RMSprop | 44 | -0.11750000715255737 | -3.141519749164581 | 2.716202436387539 |
| RMSprop | 56 | -10.775199592113495 | -17.1717415727675 | -4.034187228232627 |
| RMSprop | 64 | -0.10249996185302734 | -5.773042349703611 | 5.576587492786347 |

Appendix tables are generated from every row of `noisy_quadratic/per_seed.csv`,
`ordering_bias_sweep/paired_gains.csv`, `accuracy_summary.csv` (policy rows),
`endpoint_contrasts.csv`, and `noise_summary.csv`; quadratic reference losses use
`noisy_quadratic/summary.json`. Gap-closed fractions become percentages.
Switch tables use `policy_action_analysis/summary.json`: each family's counts,
all five `mean_at_lag` values for both conditions, `biased_switch_jump`,
`paired_switch_jump`, and `paired_jump_on_positive_to_negative_memory_cosine`.
Tables print the source's mean and interval endpoints, without refitting intervals.
The appendix summary table `tab:switch_summary` uses `paired_switch_jump.first_memory_pp` unchanged and
transforms each endpoint of `paired_switch_jump.log2_lr_ratio` with `100*(2**x-1)`.
The body headline, 90% mean gap closure (57–104% across five seeds), rounds `learned_mean_gap_closed=0.9005684649681942`.


### Recurrent-policy comparison

Source commit `adb38ae`, `results/recurrent_policy/comparisons.csv`.
Appendix summary table `tab:recurrent` selects `scope=biased`, `comparison=warm_gru-warm_ff`.
Every displayed mean and CI endpoint is 100 times the accuracy fraction below.
Appendix `recurrent_tables.tex` covers every scope and comparison in that CSV,
plus every mean and SD in `summary.csv`. Wins and seed counts are unchanged.
Settings, parameter counts, seeds, and drift caveats use `design.json`, `README.md`,
and `drift.csv`. No experiment or bootstrap is rerun by the exporter.

| Suite | Family | Mean difference | CI low | CI high | Wins |
|---|---|---|---|---|---|
| regular | SGD | -0.0005995560354656648 | -0.006238714795973569 | 0.005270837063590679 | 3 |
| regular | Adam | -0.0014542221360736018 | -0.004134089233146752 | 0.0010285699102613587 | 2 |
| regular | AdamW | -0.0026651124159494887 | -0.0061863572117355145 | 0.0005133447233173682 | 1 |
| regular | RMSprop | 0.0002917782465617247 | -0.0006448570208417044 | 0.0010854482468631538 | 4 |
| extreme | SGD | 0.01609657227993013 | 0.0007250976788678483 | 0.0326464064570942 | 4 |
| extreme | Adam | -0.001957569739648268 | -0.011374891498791324 | 0.0075374026718948465 | 2 |
| extreme | AdamW | 0.0024195710250309644 | -0.014330092450337738 | 0.021052152487848474 | 2 |
| extreme | RMSprop | -0.010373571036117423 | -0.019523525674162153 | -0.003208567430664388 | 0 |