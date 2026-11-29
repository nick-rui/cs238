"""Summarize paired accuracy gains and visualize them against measured noise."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = Path(__file__).resolve().parents[2] / "results/ordering_bias_sweep"
NOISE = {
    "gradient_variance": "Batch-gradient variance (covariance trace)",
    "consecutive_gradient_cosine": "Consecutive-batch gradient cosine",
    "within_block_gradient_cosine": "Within-block gradient cosine",
    "boundary_gradient_cosine": "Between-block gradient cosine",
    "mean_batch_label_kl": "Mean batch label KL from uniform (nats)",
    "gradient_mean_sq_norm": "Squared norm of mean batch gradient",
}
FAMILY_STYLE = {"SGD": ("#0072B2", "o"), "Adam": ("#D55E00", "s"),
                "AdamW": ("#009E73", "^"), "RMSprop": ("#9467BD", "D")}
BASELINE_LABELS = {"cosine_regular": "Regular-tuned cosine",
                   "cosine_extreme": "Extreme-tuned cosine",
                   "fixed_regular": "Regular-tuned fixed",
                   "fixed_extreme": "Extreme-tuned fixed"}
POLICIES = ("warm_extreme", "policy_retrained")
N_BOOT = 10_000


def read_rows(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def write_rows(path, rows):
    with path.open("x", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def resample(n, rng):
    return rng.multinomial(n, np.full(n, 1 / n), size=N_BOOT) / n


def interval(boot):
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return dict(ci_low=float(lo), ci_high=float(hi))


def summarize(design, evaluation, noise):
    quotas = design["quotas"]
    doses = {int(r["quota"]): float(r["dose"]) for r in noise}
    seeds, ps = design["seeds"], design["policy_seeds"]
    rng = np.random.default_rng(238)
    ep_weights = resample(len(seeds), rng)
    pol_weights = resample(len(ps), rng)
    weights = np.einsum("bi,bj->bij", pol_weights, ep_weights)

    eval_idx = {(int(r["quota"]), r["family"], r["method"], int(r["policy_seed"]),
                 int(r["seed"])): r for r in evaluation}
    noise_idx = {(int(r["quota"]), r["reference"], int(r["seed"])): r for r in noise}
    expected_evals = len(quotas) * len(design["families"]) * len(seeds) * sum(
        len(ps) if method in POLICIES else 1 for method in design["methods"])
    expected_noise = len(quotas) * len(design["references"]) * len(seeds)
    if not len(eval_idx) == len(evaluation) == expected_evals:
        raise ValueError("Unexpected or duplicate evaluation records")
    if not len(noise_idx) == len(noise) == expected_noise:
        raise ValueError("Unexpected or duplicate gradient probe records")

    noise_rows = []
    for q in quotas:
        for ref in design["references"]:
            for metric in NOISE:
                values = np.array([float(noise_idx[q, ref, seed][metric]) for seed in seeds])
                if not np.isfinite(values).all():
                    raise ValueError(f"Nonfinite gradient measurement: {metric}")
                noise_rows.append(dict(quota=q, dose=doses[q], reference=ref, metric=metric,
                                       mean=float(values.mean()), **interval(ep_weights @ values)))

    accuracies, gains, contrasts = [], [], []
    for family in design["families"]:
        by_dose = {}
        for q in quotas:
            by_dose[q] = accs = {}
            for method in design["methods"]:
                rows = [[eval_idx[q, family, method, p, seed] for seed in seeds]
                        for p in (ps if method in POLICIES else [-1])]
                values = 100 * np.array([[0.0 if r["failed"] == "True" else float(r["accuracy"])
                                          for r in row] for row in rows])
                if not (np.isfinite(values) & (values >= 0) & (values <= 100)).all():
                    raise ValueError(f"Invalid accuracy: {family}/{method}/{q}")
                accs[method] = values
                accuracies.append(dict(quota=q, dose=doses[q], family=family, method=method,
                                       accuracy_pct=float(values.mean()), episodes=values.size,
                                       failures=sum(r["failed"] == "True" for row in rows for r in row)))
        for policy in POLICIES:
            for baseline in BASELINE_LABELS:
                deltas = {}
                for q in quotas:
                    accs = by_dose[q]
                    d = deltas[q] = accs[policy] - accs[baseline]
                    gains.append(dict(quota=q, dose=doses[q], family=family, policy=policy,
                                      baseline=baseline, gain_pp=float(d.mean()),
                                      **interval(np.einsum("bij,ij->b", weights, d))))
                d = deltas[quotas[-1]] - deltas[quotas[0]]
                contrasts.append(dict(family=family, policy=policy, baseline=baseline,
                                      first_quota=quotas[0], last_quota=quotas[-1],
                                      gain_change_pp=float(d.mean()),
                                      **interval(np.einsum("bij,ij->b", weights, d))))
    return accuracies, gains, contrasts, noise_rows


def plot(out, gains, noise, comparator):
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                         "pdf.fonttype": 42, "savefig.dpi": 200})
    fig, axes = plt.subplots(2, 2, figsize=(9, 5.8), sharex="col", sharey=True,
                            layout="constrained")
    metrics = ("gradient_variance", "consecutive_gradient_cosine")
    for i, regime in enumerate(("regular", "extreme")):
        baseline = f"{comparator}_{regime}"
        for j, metric in enumerate(metrics):
            ax = axes[i, j]
            x = {r["quota"]: r["mean"] for r in noise
                 if r["reference"] == "shuffled_step100" and r["metric"] == metric}
            ax.axhline(0, color="#747474", linewidth=0.9, zorder=0)
            ax.grid(axis="y", color="#ececec", linewidth=0.65, zorder=0)
            ax.set_axisbelow(True)
            for family, (color, marker) in FAMILY_STYLE.items():
                rows = [r for r in gains if (r["family"], r["policy"], r["baseline"]) ==
                        (family, "warm_extreme", baseline)]
                rows.sort(key=lambda r: r["quota"])
                xs = [x[r["quota"]] for r in rows]
                ys = np.array([r["gain_pp"] for r in rows])
                ci = np.array([[r["ci_low"], r["ci_high"]] for r in rows])
                ax.plot(xs, ys, color=color, marker=marker, label=family, lw=1.45, ms=4.1)
                ax.vlines(xs, ci[:, 0], ci[:, 1], color=color, alpha=.50, lw=.85)
            ax.set_title(BASELINE_LABELS[baseline], loc="left", fontsize=10, fontweight="bold")
            if i == 1:
                ax.set_xlabel(NOISE[metric])
    fig.supylabel("Warm policy gain in final test accuracy (pp)")
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="outside upper center",
               ncols=4, frameon=False)
    for suffix in ("pdf", "png"):
        with (out / f"policy_gain_vs_{comparator}.{suffix}").open("xb") as f:
            fig.savefig(f, format=suffix)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    out = args.out
    design = json.loads((out / "design.json").read_text())
    acc, gains, contrasts, noise = summarize(
        design, read_rows(out / "evaluation.csv"), read_rows(out / "gradient_noise.csv"))
    write_rows(out / "accuracy_summary.csv", acc)
    write_rows(out / "paired_gains.csv", gains)
    write_rows(out / "endpoint_contrasts.csv", contrasts)
    write_rows(out / "noise_summary.csv", noise)
    for comparator in ("cosine", "fixed"):
        plot(out, gains, noise, comparator)


if __name__ == "__main__":
    main()
