"""Export paper plots, numeric tables, and provenance from saved results."""

import csv
import json
from pathlib import Path
from statistics import mean

HERE = Path(__file__).resolve().parent
RESULTS = HERE.parents[1] / "results"
FAMILIES = ("SGD", "Adam", "AdamW", "RMSprop")


def read_csv(path):
    with path.open() as file:
        return list(csv.DictReader(file))


def write_csv(path, rows):
    with path.open("w") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def ci(row, digits=2, keys=("mean", "low", "high"), stacked=False):
    values = [row[k] for k in keys]
    if values[0] is None:
        return "n/a"
    numbers = [f"{float(v):.{digits}f}" for v in values]
    if stacked:
        return r"\shortstack[r]{$" + numbers[0] + r"$\\$[" + ",".join(numbers[1:]) + "]$}"
    return "$" + numbers[0] + r"\ [" + ",".join(numbers[1:]) + "]$"


def table(caption, label, columns, rows):
    return "\n".join([
        r"\begingroup\scriptsize\setlength{\tabcolsep}{" + ("1pt" if len(columns) == 7 else "2.5pt") + "}",
        r"\begin{longtable}{l" + "r" * (len(columns) - 1) + "}",
        r"\caption{" + caption + r"}\label{" + label + r"}\\",
        r"\toprule", " & ".join(columns) + r"\\", r"\midrule\endfirsthead",
        r"\toprule", " & ".join(columns) + r"\\", r"\midrule\endhead",
        r"\bottomrule\endfoot", *[" & ".join(row) + r"\\" for row in rows],
        r"\end{longtable}\endgroup", "",
    ])


qdir = RESULTS / "noisy_quadratic"
trajectories = read_csv(qdir / "trajectories.csv")
quad = []
for step in range(1, 41):
    rows = [r for r in trajectories if int(r["step"]) == step]
    rates = [float(r["learned_lr"]) for r in rows]
    quad.append(dict(t=step - 1, learned=mean(rates), low=min(rates), high=max(rates),
                     optimal=float(rows[0]["optimal_lr"]), constant=float(rows[0]["constant_lr"])))
write_csv(HERE / "figures/quadratic.csv", quad)
summary = json.loads((qdir / "summary.json").read_text())
seeds = read_csv(qdir / "per_seed.csv")
text = table(
    "Noisy-quadratic terminal loss per coordinate. The open-loop references are exact expectations; policy loss averages held-out noise paths.",
    "tab:quadratic_reference", ["Method", "Terminal loss"],
    [["Best constant", f"{summary['constant_final_expected_loss']:.8f}"],
     ["Best predetermined schedule", f"{summary['optimal_final_expected_loss']:.8f}"],
     ["Mean feedback policy", f"{summary['learned_mean_final_loss']:.8f}"],
     ["Mean LR replay", f"{mean(float(r['final_loss_mean_lr_replay']) for r in seeds):.8f}"]])
text += table(
    "Quadratic seed results. SE is Monte Carlo standard error over noise paths, not uncertainty across policy seeds. Gap closed uses the exact constant and open-loop reference losses.",
    "tab:quadratic_seeds", ["Seed", "Feedback loss", "MC SE", "Mean LR replay", "Gap closed (\\%)", "Log-LR RMSE"],
    [[r["policy_seed"], f"{float(r['final_loss']):.8f}", f"{float(r['final_loss_mc_se']):.8f}",
      f"{float(r['final_loss_mean_lr_replay']):.8f}", f"{100*float(r['gap_closed']):.2f}",
      f"{float(r['log_lr_rmse']):.4f}"] for r in seeds])
(HERE / "quadratic_tables.tex").write_text(text)

severity = read_csv(RESULTS / "extreme_generated/severity_bins.csv")
write_csv(HERE / "figures/severity_sgd.csv", [
    {key: row[key] for key in ("bin", "mean_difference", "ci_low", "ci_high")}
    for row in severity
    if row["family"] == "SGD" and row["comparison"] == "warm_extreme-cosine_extreme"
])

sdir = RESULTS / "ordering_bias_sweep"
gains = read_csv(sdir / "paired_gains.csv")
plotted = [r for r in gains if r["policy"] == "warm_extreme" and r["baseline"] == "cosine_extreme"]
for family in FAMILIES:
    write_csv(HERE / f"figures/dose_{family}.csv", [r for r in plotted if r["family"] == family])
accuracies = read_csv(sdir / "accuracy_summary.csv")
baselines = ("fixed_regular", "fixed_extreme", "cosine_regular", "cosine_extreme")
text = ""
for policy, title in [("warm_extreme", "Extreme warm policy"), ("policy_retrained", "Extreme policy")]:
    rows = []
    for family in FAMILIES:
        rows.append([r"\multicolumn{6}{l}{" + family + "}", "", "", "", "", ""])
        rows[-1] = [rows[-1][0]]
        for quota in (0, 8, 16, 24, 32, 44, 56, 64):
            acc = next(r for r in accuracies if r["method"] == policy and r["family"] == family and int(r["quota"]) == quota)
            row = [str(quota), f"{float(acc['accuracy_pct']):.2f}"]
            for baseline in baselines:
                r = next(r for r in gains if r["policy"] == policy and r["family"] == family and int(r["quota"]) == quota and r["baseline"] == baseline)
                row.append(ci(r, keys=("gain_pp", "ci_low", "ci_high")))
            rows.append(row)
    text += table(title + " ordering-bias sweep. We report policy accuracy (percent) and policy-minus-comparator differences (percentage points) at every number of reserved slots. Brackets show pointwise 95\\% CIs. R and E denote Regular and Extreme comparators (Table~\\ref{tab:glossary}).",
                  "tab:dose_" + policy, ["$q$", "Accuracy", "R constants", "E constants", "R cosine", "E cosine"], rows)
contrasts = read_csv(sdir / "endpoint_contrasts.csv")
comparator_labels = {
    "fixed_regular": "Regular constants",
    "fixed_extreme": "Extreme constants",
    "cosine_regular": "Regular cosine",
    "cosine_extreme": "Extreme cosine",
}
text += table("Change in policy gain from shuffled to fully sorted ordering, in percentage points, with paired 95\\% CIs. W denotes Extreme warm policy and E denotes Extreme policy.",
              "tab:dose_endpoints", ["Family", "Policy", "Comparator", "Change in gain"],
              [[r["family"], "W" if r["policy"] == "warm_extreme" else "E", comparator_labels[r["baseline"]], ci(r, keys=("gain_change_pp", "ci_low", "ci_high"))] for r in contrasts])
noise = read_csv(sdir / "noise_summary.csv")
metrics = ("gradient_variance", "consecutive_gradient_cosine", "within_block_gradient_cosine", "boundary_gradient_cosine", "mean_batch_label_kl", "gradient_mean_sq_norm")
for reference in ("initial", "shuffled_step100"):
    rows = []
    for quota in (0, 8, 16, 24, 32, 44, 56, 64):
        rows.append([str(quota)] + [ci(next(r for r in noise if r["reference"] == reference and int(r["quota"]) == quota and r["metric"] == metric), 3, ("mean", "ci_low", "ci_high"), stacked=True) for metric in metrics])
    text += table("Gradient measurements at the " + ("initial classifier" if reference == "initial" else "shared classifier after shuffled warmup") + ". Brackets show 95\\% CIs over episode seeds. Adj., within, and switch are gradient cosines; KL measures label bias, and the last column is the squared mean-gradient norm.",
                  "tab:noise_" + reference, ["$q$", "Variance", "Adj.", "Within", "Switch", "KL", "$\\|\\bar g\\|^2$"], rows)
(HERE / "sweep_tables.tex").write_text(text)

actions = json.loads((RESULTS / "policy_action_analysis/summary.json").read_text())
# The caption and label of this table are in new_experiments.tex; this file holds the tabular.
switch_summary = [
                  r"\begin{tabular}{lrr}", r"\toprule",
                  r"Family & Memory (pp) & LR (\%)\\", r"\midrule"]
for family, data in actions["families"].items():
    jump = data["paired_switch_jump"]
    lr = {k: 100 * (2 ** v - 1) for k, v in jump["log2_lr_ratio"].items()}
    switch_summary.append(family + " & " + ci(jump["first_memory_pp"]) + " & " + ci(lr) + r"\\")
switch_summary += [r"\bottomrule", r"\end{tabular}", ""]
(HERE / "switch_summary.tex").write_text("\n".join(switch_summary))
metrics = ("log2_lr_ratio", "first_memory_pp", "log10_second_innovation_ratio", "log10_wd", "memory_cosine", "previous_gradient_cosine")
columns = ["Lag / condition", "LR", "First memory", "Second memory", "WD", "Memory cosine", "Previous cosine"]
text = table("Eligible switch windows and positive-to-negative memory-cosine flips. Counts pool policy seeds, episode seeds, and boundaries, not independent observations.",
             "tab:switch_counts", ["Family", "Boundaries", "Paired windows", "Inactive exclusions", "Flips"],
             [[f, str(len(d["eligible_boundaries"])), str(d["paired_windows"]), str(d["excluded_inactive_windows"]), str(d["positive_to_negative_memory_cosine"])] for f, d in actions["families"].items()])
for family, d in actions["families"].items():
    rows = [[f"{lag} / {label}"] + [ci(d["mean_at_lag"][condition][str(lag)][metric], 3, stacked=True) for metric in metrics]
            for condition, label in (("biased", "biased"), ("matched_mixed", "shuffle")) for lag in range(-2, 3)]
    text += table(family + " observations and settings at every lag, with pointwise 95\\% CIs. LR and second memory use log ratios to constants; first memory uses percentage-point differences, and WD uses absolute log coefficients. Definitions appear in the text.",
                  "tab:switch_lags_" + family, columns, rows)
for kind, title in [("biased_switch_jump", "Biased-episode switch jumps"), ("paired_switch_jump", "Switch jumps minus matched shuffled jumps"), ("paired_jump_on_positive_to_negative_memory_cosine", "Paired switch jumps on positive-to-negative alignment flips")]:
    text += table(title + ", with pointwise 95\\% CIs. LR and second-memory changes are log ratios; first-memory changes are percentage points. Cosine changes are in absolute units.",
                  "tab:" + kind, ["Family"] + columns[1:],
                  [[family] + [ci(d[kind][metric], 3, stacked=True) for metric in metrics] for family, d in actions["families"].items()])
(HERE / "switch_tables.tex").write_text(text)

recurrent = read_csv(RESULTS / "recurrent_policy/comparisons.csv")
recurrent_summary = read_csv(RESULTS / "recurrent_policy/summary.csv")


def recurrent_ci(row, stacked=False):
    return ci({k: 100 * float(row[k]) for k in ("mean_difference", "ci95_lo", "ci95_hi")},
              keys=("mean_difference", "ci95_lo", "ci95_hi"), stacked=stacked)


# The caption and label of this table are in new_experiments.tex; this file holds the tabular.
body = [
        r"\begin{tabular}{lrr}", r"\toprule",
        r"Family & Regular & Extreme\\", r"\midrule"]
for family in FAMILIES:
    body.append(family + " & " + " & ".join(
        recurrent_ci(next(r for r in recurrent if r["suite"] == suite and r["family"] == family
                          and r["scope"] == "biased" and r["comparison"] == "warm_gru-warm_ff"))
        for suite in ("regular", "extreme")) + r"\\")
body += [r"\bottomrule", r"\end{tabular}", ""]
(HERE / "recurrent_summary.tex").write_text("\n".join(body))
text = ""
for suite in ("regular", "extreme"):
    for family in FAMILIES:
        rows = []
        comparisons = [r for r in recurrent if r["suite"] == suite and r["family"] == family]
        for r in comparisons:
            if r["comparison"] != "warm_gru-warm_ff":
                continue
            scope = r["scope"]
            row = [scope.replace("_", r"\_")]
            for variant in ("fixed", "warm_ff", "warm_gru"):
                a = next(a for a in recurrent_summary if a["suite"] == suite and a["family"] == family
                         and a["scope"] == scope and a["variant"] == variant)
                row.append(r"\shortstack[r]{$" + f"{100*float(a['mean']):.2f}" + r"$\\$\pm "
                           + f"{100*float(a['sd']):.2f}" + "$}")
            for comparator in ("warm_ff", "fixed"):
                d = next(d for d in comparisons if d["scope"] == scope
                         and d["comparison"] == "warm_gru-" + comparator)
                row.append(recurrent_ci(d, stacked=True) + " " + d["wins"] + "/" + d["seeds"])
            rows.append(row)
        text += table(suite.capitalize() + " " + family + " recurrent comparison. Accuracy is percent, with SD across policy seeds. Constants use one setting (SD zero by convention). Gains are percentage points with paired 95\\% CIs and counts of policies with higher means. Warm denotes the feedforward warm policy (Regular or Extreme warm policy); GRU denotes the corresponding recurrent policy (Table~\\ref{tab:glossary}). Biased excludes mixed (shuffled); all includes it.",
                      "tab:recurrent_" + suite + "_" + family,
                      ["Scope", "Constants", "Warm", "GRU", "GRU minus Warm", "GRU minus constants"], rows)
(HERE / "recurrent_tables.tex").write_text(text)

audit = ["## New experiment plots and tables", "",
         "Generated by `prepare_new_results.py` from committed records; no experiment is rerun.",
         "Quadratic plot (`fig:quadratic`): each row below uses `results/noisy_quadratic/trajectories.csv`,",
         "filter `step=t+1`, all five policy seeds. Learned/low/high are the mean/min/max of",
         "`learned_lr`; optimal and constant are the shared `optimal_lr` and `constant_lr`.",
         "The range is between policy-seed mean schedules, not a confidence interval.", "",
         "| t | Learned | Low | High | Open loop | Constant |", "|---|---|---|---|---|---|"]
audit += ["| " + " | ".join(str(v) for v in r.values()) + " |" for r in quad]
audit += ["", "Dose panel (`fig:severity`, right): `results/ordering_bias_sweep/paired_gains.csv`,",
          "filter `policy=warm_extreme`, `baseline=cosine_extreme`. The columns below are",
          "`family`, `quota`, `gain_pp`, `ci_low`, `ci_high`, copied without rounding.", "",
          "| Family | q | Gain | CI low | CI high |", "|---|---|---|---|---|"]
audit += ["| " + " | ".join(r[k] for k in ("family", "quota", "gain_pp", "ci_low", "ci_high")) + " |" for r in plotted]
audit += ["", "Appendix tables are generated from every row of `noisy_quadratic/per_seed.csv`,",
          "`ordering_bias_sweep/paired_gains.csv`, `accuracy_summary.csv` (policy rows),",
          "`endpoint_contrasts.csv`, and `noise_summary.csv`; quadratic reference losses use",
          "`noisy_quadratic/summary.json`. Gap-closed fractions become percentages.",
          "Switch tables use `policy_action_analysis/summary.json`: each family's counts,",
          "all five `mean_at_lag` values for both conditions, `biased_switch_jump`,",
          "`paired_switch_jump`, and `paired_jump_on_positive_to_negative_memory_cosine`.",
          "Tables print the source's mean and interval endpoints, without refitting intervals.",
          "The appendix summary table `tab:switch_summary` uses `paired_switch_jump.first_memory_pp` unchanged and",
          "transforms each endpoint of `paired_switch_jump.log2_lr_ratio` with `100*(2**x-1)`.",
          "The body headline, 90% mean gap closure (57–104% across five seeds), rounds `learned_mean_gap_closed=0.9005684649681942`.", ""]
audit += ["", "### Recurrent-policy comparison", "",
          "Source commit `adb38ae`, `results/recurrent_policy/comparisons.csv`.",
          "Appendix summary table `tab:recurrent` selects `scope=biased`, `comparison=warm_gru-warm_ff`.",
          "Every displayed mean and CI endpoint is 100 times the accuracy fraction below.",
          "Appendix `recurrent_tables.tex` covers every scope and comparison in that CSV,",
          "plus every mean and SD in `summary.csv`. Wins and seed counts are unchanged.",
          "Settings, parameter counts, seeds, and drift caveats use `design.json`, `README.md`,",
          "and `drift.csv`. No experiment or bootstrap is rerun by the exporter.", "",
          "| Suite | Family | Mean difference | CI low | CI high | Wins |",
          "|---|---|---|---|---|---|"]
audit += ["| " + " | ".join(r[k] for k in ("suite", "family", "mean_difference", "ci95_lo", "ci95_hi", "wins")) + " |"
          for r in recurrent if r["scope"] == "biased" and r["comparison"] == "warm_gru-warm_ff"]
path = HERE / "table_number_sources.md"
marker = "## New experiment plots and tables"
path.write_text(path.read_text().split(marker)[0].rstrip() + "\n\n" + "\n".join(audit))
