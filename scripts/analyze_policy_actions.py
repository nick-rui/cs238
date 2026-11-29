"""Analyze saved MNIST policy evaluations; replay only missing observations."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import gzip
import importlib.util
import json
import math
import multiprocessing
import os
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
FAMILIES = ("SGD", "Adam", "AdamW", "RMSprop")
POLICY_SEEDS = tuple(range(338, 343))
ACTIONS = ("log2_lr_ratio", "first_memory_pp", "log10_second_innovation_ratio", "log10_wd")
APPLIED_KEYS = ("lr", "momentum", "second_decay", "weight_decay")
COSINES = ("memory_cosine", "previous_gradient_cosine")
REL = np.arange(-2, 3)
BIN_EDGES = (-2, -0.5, -0.15, 0.15, 0.5, 2)


def load_stress():
    if os.getenv("CS238_DATASET", "mnist") != "mnist":
        raise ValueError("These saved policy traces require MNIST")
    spec = importlib.util.spec_from_file_location(
        "policy_action_stress", ROOT / "experiments/extreme_orderings/run.py"
    )
    stress = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(stress)
    return stress


def trace_key(row):
    return row["order"], int(row["seed"]), int(row["step"])


def read_traces(path, policy_seed):
    with gzip.open(path, "rt", newline="") as file:
        return {
            trace_key(r): r for r in csv.DictReader(file)
            if r["variant"] == "policy" and int(r["policy_seed"]) == policy_seed
        }


def replay_traces(stress, family, policy_seed, saved_rows):
    import torch

    if policy_seed < 340:
        folder = stress.FAMILY_ROOT / f"{family}_gradient_{policy_seed}"
    else:
        folder = RESULTS / "additional_seeds/training" / f"{family}_gradient_{policy_seed}"
    saved = torch.load(folder / "best.pt", map_location="cpu", weights_only=True)
    policy = stress.f.policy(family, "gradient", policy_seed)
    policy.load_state_dict(saved["policy"])
    policy.eval().requires_grad_(False)
    observations = []
    rows = {}
    drift = {action: {"max_abs": 0.0, "outside_tolerance": 0} for action in APPLIED_KEYS}
    active_mismatches = 0
    with policy.register_forward_pre_hook(lambda _, args: observations.append(args[0].detach().numpy())):
        for order in stress.ORDERS:
            for i in range(0, len(stress.SEEDS), 4):
                seeds = stress.SEEDS[i:i + 4]
                observations.clear()
                _, replay, *_ = stress.f.rollout(
                    family, "gradient", seeds, [order] * len(seeds), pol=policy, trace=True
                )
                obs = np.stack(observations)
                for r in replay:
                    key = trace_key(r)
                    reference = saved_rows[key]
                    for action in APPLIED_KEYS:
                        expected = float(reference[action])
                        drift[action]["max_abs"] = max(drift[action]["max_abs"], abs(r[action] - expected))
                        drift[action]["outside_tolerance"] += not math.isclose(
                            r[action], expected, rel_tol=2e-4, abs_tol=1e-8
                        )
                    active_mismatches += str(r["active"]) != reference["active"]
                    memory, previous = obs[r["step"] // 5 - 1, seeds.index(r["seed"]), -2:]
                    r["obs_grad_momentum_cosine"] = float(memory)
                    r["obs_grad_previous_cosine"] = float(previous)
                    rows[key] = r
    return rows, {"active_mismatches": active_mismatches, "action_drift": drift}


def load_family(stress, family):
    fixed = json.loads((stress.FAMILY_ROOT / f"{family}_baseline.json").read_text())["config"]
    data = np.empty((len(POLICY_SEEDS), len(stress.SEEDS), len(stress.ORDERS), 40, 6))
    active = np.empty(data.shape[:-1], dtype=bool)
    replay_drift = {}
    for p, policy_seed in enumerate(POLICY_SEEDS):
        path = stress.OUT / f"{family}_traces.csv.gz" if policy_seed < 340 else (
            RESULTS / "additional_seeds/extreme" / f"{family}_{policy_seed}" / "traces.csv.gz"
        )
        rows = read_traces(path, policy_seed)
        if family != "SGD":
            rows, replay_drift[policy_seed] = replay_traces(stress, family, policy_seed, rows)
        for i, seed in enumerate(stress.SEEDS):
            for o, order in enumerate(stress.ORDERS):
                trajectory = [rows[order, seed, step] for step in range(5, 201, 5)]
                lr, first, wd, cosine, previous = (
                    np.array([float(r[k]) for r in trajectory]) for k in (
                        "lr", "momentum", "weight_decay",
                        "obs_grad_momentum_cosine", "obs_grad_previous_cosine",
                    )
                )
                second = np.full(40, np.nan)
                if family != "SGD":
                    decay = np.array([float(r["second_decay"]) for r in trajectory])
                    second = np.log10((1 - decay) / (1 - fixed.get("beta2", fixed.get("alpha"))))
                with np.errstate(divide="ignore"):
                    log_wd = np.nan_to_num(np.log10(wd), nan=np.nan, neginf=-20)
                data[p, i, o] = np.column_stack((
                    np.log2(lr / fixed["lr"]),
                    100 * (first - fixed.get("beta1", fixed.get("momentum"))),
                    second, log_wd, cosine, previous,
                ))
                active[p, i, o] = [str(r["active"]) == "True" for r in trajectory]
        source = "saved" if family == "SGD" else "replayed from frozen checkpoint"
        print(f"{family} seed {policy_seed}: {len(rows)} decisions ({source})", flush=True)
    return data, active, fixed, replay_drift


def event_windows(events, interval, n_decisions):
    """Map zero-indexed batch boundaries to the first policy decision at/after them."""
    boundaries = sorted({event[k] for event in events for k in ("start", "end")})
    switches = [(b, (b + interval - 1) // interval) for b in boundaries if 0 < b < interval * n_decisions]
    return [
        (batch, tick + REL)
        for batch, tick in switches
        if 0 <= tick + REL[0] and tick + REL[-1] < n_decisions
        and all(other == batch or not (
            interval * (tick + REL[0]) < other <= interval * (tick + REL[-1])
        ) for other, _ in switches)
    ]


def align_events(stress, data, active):
    # One event index per order and boundary; the extreme stream fixes timings across seeds.
    mixed = stress.ORDERS.index("mixed")
    biased_paths, mixed_paths, valid, design = [], [], [], []
    for o, order in enumerate(stress.ORDERS):
        _, schedule, _ = stress.stream(stress.SEEDS[0], order)
        windows = event_windows(schedule, 5, data.shape[3])
        for batch, ticks in windows:
            biased_paths.append(data[:, :, o, ticks])
            mixed_paths.append(data[:, :, mixed, ticks])
            valid.append(np.all(active[:, :, o, ticks] & active[:, :, mixed, ticks], axis=-1))
            design.append({"order": order, "boundary_batch": batch, "decision_delay_batches": int(ticks[2] * 5 - batch)})
    return (
        np.stack(biased_paths, axis=2), np.stack(mixed_paths, axis=2),
        np.stack(valid, axis=2), design,
    )


def crossed_weights(n_policy, n_episode, n_boot, rng):
    """Independent cluster draws for crossed policy and paired episode seeds."""
    p = rng.multinomial(n_policy, np.full(n_policy, 1 / n_policy), size=n_boot)
    e = rng.multinomial(n_episode, np.full(n_episode, 1 / n_episode), size=n_boot)
    return (p[:, :, None] * e[:, None, :]).reshape(n_boot, -1)


def estimate(values, weights, mask):
    """Pool eligible switches and bootstrap the crossed seed pairs."""
    valid = np.isfinite(values) & mask[..., None]
    counts = valid.sum(axis=2).reshape(weights.shape[1], -1)
    sums = np.where(valid, values, 0).sum(axis=2).reshape(counts.shape)
    total = counts.sum(axis=0)
    mean = np.full_like(total, np.nan, dtype=float)
    np.divide(sums.sum(axis=0), total, where=total > 0, out=mean)
    low = np.full_like(mean, np.nan)
    high = np.full_like(mean, np.nan)
    use = total > 0
    if use.any():
        denominator = weights @ counts[:, use].astype(float)
        boot = np.full_like(denominator, np.nan)
        np.divide(weights @ sums[:, use], denominator, where=denominator > 0, out=boot)
        low[use], high[use] = np.nanquantile(boot, [0.025, 0.975], axis=0)
    return np.stack((mean, low, high), axis=-1)


def interval_record(stats):
    return dict(zip(("mean", "low", "high"), (float(x) if np.isfinite(x) else None for x in stats)))


def analyze(stress, data, active, weights):
    biased, mixed, valid, design = align_events(stress, data, active)
    jump = biased[:, :, :, 2] - biased[:, :, :, 1]
    excess = jump - (mixed[:, :, :, 2] - mixed[:, :, :, 1])
    flips = (biased[:, :, :, 1, 4] > 0) & (biased[:, :, :, 2, 4] < 0)
    delta = jump[..., 4]
    bins, counts = [], []
    for lo, hi in zip(BIN_EDGES[:-1], BIN_EDGES[1:]):
        selected = valid & (delta >= lo) & (delta <= hi if hi == BIN_EDGES[-1] else delta < hi)
        counts.append(int(selected.sum()))
        bins.append(estimate(excess[..., :4], weights, selected))

    pooled_paths = np.stack([
        np.stack([estimate(arm[:, :, :, tick], weights, valid) for tick in range(len(REL))])
        for arm in (biased, mixed)
    ])
    stats = {
        "eligible_boundaries": design,
        "paired_windows": int(valid.sum()),
        "excluded_inactive_windows": int(valid.size - valid.sum()),
        "positive_to_negative_memory_cosine": int((valid & flips).sum()),
        "mean_at_lag": {
            arm: {str(lag): {name: interval_record(pooled_paths[a, t, m])
                            for m, name in enumerate(ACTIONS + COSINES)}
                  for t, lag in enumerate(REL)}
            for a, arm in enumerate(("biased", "matched_mixed"))
        },
    }
    for label, values, mask in (
        ("biased_switch_jump", jump, valid),
        ("paired_switch_jump", excess, valid),
        ("paired_jump_on_positive_to_negative_memory_cosine", excess, valid & flips),
    ):
        stats[label] = {name: interval_record(value) for name, value in
                        zip(ACTIONS + COSINES, estimate(values, weights, mask))}
    stats["cosine_bins"] = [
        {"edges": [lo, hi], "n": n, "paired_jump": {
            name: interval_record(value) for name, value in zip(ACTIONS, estimates)
        }}
        for lo, hi, n, estimates in zip(BIN_EDGES[:-1], BIN_EDGES[1:], counts, bins)
    ]
    return pooled_paths, np.array(bins), stats


def figures(out, all_results):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import MaxNLocator

    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 9, "axes.spines.top": False,
        "axes.spines.right": False, "axes.edgecolor": "#b1bdc7",
        "axes.labelcolor": "#192531", "axes.titlecolor": "#192531",
        "xtick.color": "#314250", "ytick.color": "#314250", "pdf.fonttype": 42,
    })
    blue, gray = "#007582", "#586b81"
    headers = [
        "Gradient–memory\ncosine", "Learning rate\nlog₂(action / fixed)",
        "First memory\nvs. fixed (pp)", "Second memory\nlog₁₀(innovation / fixed)",
        "Weight decay\nlog₁₀(action)",
    ]
    measures = (4, 0, 1, 2, 3)
    ticks = ["<−0.5", "−0.5 to\n−0.15", "−0.15 to\n0.15", "0.15 to\n0.5", "≥0.5"]
    for binned in (False, True):
        cols = measures[1:] if binned else measures
        fig, axes = plt.subplots(len(FAMILIES), len(cols), figsize=(10.9, 7.5), sharex=True)
        fig.subplots_adjust(left=.09, right=.975, top=.81, bottom=.12, hspace=.44, wspace=.45)
        title = "Action jumps by change in gradient alignment" if binned else (
            "What learned optimizers do when the data block switches"
        )
        fig.text(.09, .968, title, ha="left", va="top", fontsize=17, weight="bold", color="#182b3d")
        subtitle = (
            "Action jump from −1 to 0, minus the jump at the same time in the shuffled episode."
            if binned else
            "Saved MNIST controllers · 5 policy seeds × 20 episode seeds per optimizer"
        )
        fig.text(.09, .923, subtitle, color="#41546a")
        if not binned:
            fig.legend(
                [Line2D([], [], color=blue, marker="o"), Line2D([], [], color=gray, linestyle="--")],
                ["Biased block switch", "Time-matched shuffle"],
                loc="upper left", bbox_to_anchor=(.08, .906), frameon=False, ncols=2,
            )
        for row, family in enumerate(FAMILIES):
            paths, bins, _ = all_results[family]
            for col, measure in enumerate(cols):
                ax = axes[row, col]
                if row == 0:
                    label = headers[measures.index(measure)]
                    if binned:
                        label = label.replace("(action / fixed)", "(LR ratio)").replace(
                            "vs. fixed (pp)", "change (pp)"
                        ).replace("(innovation / fixed)", "(innovation ratio)").replace(
                            "(action)", "(WD ratio)"
                        )
                    ax.set_title(label, weight="bold", pad=10, fontsize=9)
                if col == 0:
                    ax.set_ylabel(family, weight="bold")
                if family == "SGD" and measure == 2:
                    ax.text(.5, .5, "Not applicable", ha="center", va="center", color=gray, transform=ax.transAxes)
                    ax.set_axis_off()
                    continue
                ax.yaxis.set_major_locator(MaxNLocator(4))
                ax.grid(axis="y", color="#e8edf1", linewidth=.7)
                ax.set_axisbelow(True)
                if binned:
                    ax.axhline(0, color="#adb7bf", lw=.8)
                    mean, low, high = bins[:, measure].T
                    x = np.arange(len(ticks))
                    ax.vlines(x, low, high, color=blue, lw=1.5)
                    ax.plot(x, mean, "o", ms=4, color=blue)
                    ax.set_xticks(x, ticks, fontsize=7)
                else:
                    if measure == 4:
                        ax.axhline(0, color="#adb7bf", lw=.8)
                    ax.axvline(0, color="#a7b3be", lw=1)
                    for arm, color, ls in ((1, gray, "--"), (0, blue, "-")):
                        mean, low, high = paths[arm, :, measure].T
                        ax.fill_between(REL, low, high, color=color, alpha=.15, linewidth=0)
                        ax.plot(REL, mean, color=color, ls=ls, lw=1.6, marker="o" if arm == 0 else None, ms=3)
                    ax.set_xticks(REL)
        xlabel = (
            "Change in gradient–memory cosine at the switch" if binned else
            "Policy decisions from switch (one decision every five minibatches)"
        )
        fig.supxlabel(xlabel, y=.055, fontsize=10, weight="bold")
        fig.text(.09, .022, "95% crossed bootstrap intervals over policy and episode seeds.", color="#41546a")
        stem = out / ("cosine_sensitivity" if binned else "block_switches")
        fig.savefig(stem.with_suffix(".png"), dpi=180)
        fig.savefig(stem.with_suffix(".pdf"))
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=RESULTS / "policy_action_analysis")
    parser.add_argument("--bootstrap", type=int, default=2000)
    parser.add_argument("--jobs", type=int, default=1, choices=range(1, len(FAMILIES) + 1))
    args = parser.parse_args()
    if args.bootstrap < 1:
        parser.error("--bootstrap must be positive")
    # Reserve the directory before reading inputs; never replace earlier results.
    args.out.mkdir()
    stress = load_stress()
    weights = crossed_weights(len(POLICY_SEEDS), len(stress.SEEDS), args.bootstrap, np.random.default_rng(238))
    summary = {
        "policy_seeds": list(POLICY_SEEDS), "episode_seeds": stress.SEEDS,
        "bootstrap_resamples": args.bootstrap, "families": {},
    }
    if args.jobs == 1:
        results = [analyze_family(family, weights, stress) for family in FAMILIES]
    else:
        with ProcessPoolExecutor(max_workers=args.jobs, mp_context=multiprocessing.get_context("spawn")) as workers:
            pending = [workers.submit(analyze_family, family, weights) for family in FAMILIES]
            results = [job.result() for job in pending]
    all_results = dict(zip(FAMILIES, results))
    summary["families"] = {family: result[2] for family, result in all_results.items()}
    figures(args.out, all_results)
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    print(f"Wrote two figures (PDF + PNG) and summary.json to {args.out}")


def analyze_family(family, weights, stress=None):
    if stress is None:
        stress = load_stress()
    data, active, fixed, replay_drift = load_family(stress, family)
    paths, bins, stats = analyze(stress, data, active, weights)
    return paths, bins, stats | {"tuned_fixed": fixed, "replay_drift": replay_drift}


if __name__ == "__main__":
    main()
