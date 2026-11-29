"""Train the SGD learning-rate controller on an isotropic noisy quadratic."""

import argparse
import csv
import json
from pathlib import Path
import sys

import matplotlib
import numpy as np
import torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments/recovery_study"))
from sgd_controller import policy, policy_action, reinforce_step, update_lr

STEPS = 40
DIM = 128
Q0 = 1 / 9
START_LR = 0.1
MIN_LR, MAX_LR = 0.001, 0.3
POLICY_SEEDS = (338, 339, 340, 341, 342)
EVAL_SEED = 238000


def optimal_schedule():
    return 1 / (1 / Q0 + 1 + np.arange(STEPS))


def expected_loss(schedule):
    q = Q0
    path = [q / 2]
    for lr in schedule:
        q = (1 - lr) ** 2 * q + lr ** 2
        path.append(q / 2)
    return np.array(path)


def best_constant_lr():
    lo, hi = MIN_LR, MAX_LR
    for _ in range(60):
        lr = (lo + hi) / 2
        r = 1 - lr
        derivative_sign = (
            -Q0 + lr / (2 - lr)
            + (1 - r ** (2 * STEPS)) / (STEPS * (1 + r) ** 2 * r ** (2 * STEPS - 1))
        )
        if derivative_sign > 0:
            hi = lr
        else:
            lo = lr
    return (lo + hi) / 2


def rollout(noise, pol=None, schedule=None, training=False):
    n = noise.shape[1]
    theta = torch.full_like(noise[0], Q0 ** 0.5)
    lr = torch.full((n,), START_LR, dtype=noise.dtype)
    initial = torch.full_like(lr, Q0 / 2)
    prev, trend = initial, torch.zeros_like(lr)
    previous_gradient = torch.zeros_like(theta)
    rates, losses, logs, rewards = [], [initial], [], []
    for t, epsilon in enumerate(noise):
        g = theta + epsilon
        if schedule is None:
            norm = g.norm(dim=1)
            alignment = (g * previous_gradient).sum(1) / (
                norm * previous_gradient.norm(dim=1) + 1e-12
            )
            obs = torch.stack([
                (lr / START_LR).log(),
                torch.zeros_like(lr),
                torch.full_like(lr, -1),
                torch.full_like(lr, t / (STEPS - 1)),
                ((prev + 1e-8) / (initial + 1e-8)).log(),
                trend,
                (norm + 1e-8).log() / 10,
                alignment,
                alignment,
            ], dim=1)
            action, logp = policy_action(pol, obs, training)
            lr = update_lr(lr, action[:, 0])
            logs.append(logp)
        else:
            lr = torch.full_like(lr, float(schedule[t]))
        theta = theta - lr[:, None] * g
        current = theta.square().mean(1) / 2
        trend = (prev + 1e-8).log() - (current + 1e-8).log()
        rewards.append((prev - current) / initial)
        prev, previous_gradient = current, g
        rates.append(lr)
        losses.append(current)
    return (torch.stack(rates, 1), torch.stack(losses, 1),
            torch.stack(logs, 1) if logs else None, torch.stack(rewards, 1))


def train(seed, updates, batch_size):
    torch.manual_seed(seed)
    generator = torch.Generator().manual_seed(2_000_000 + seed)
    pol = policy("lr_only", seed)
    opt = torch.optim.Adam(pol.parameters(), lr=0.003)
    partners = (torch.arange(batch_size) + batch_size // 2) % batch_size
    for _ in range(updates):
        noise = torch.randn(STEPS, batch_size, DIM, generator=generator)
        _, _, logp, rewards = rollout(noise, pol=pol, training=True)
        reinforce_step(pol, opt, logp, rewards, partners)
    return pol.eval()


def write_csv(path, rows):
    with path.open("x", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def plot(out, oracle, constant, rates, losses):
    fig, (left, right) = plt.subplots(1, 2, figsize=(9.2, 3.4), layout="constrained")
    for ax, steps, series, optimal, fixed in [
        (left, np.arange(1, STEPS + 1), rates, oracle, constant),
        (right, np.arange(STEPS + 1), losses, expected_loss(oracle), expected_loss(constant)),
    ]:
        ax.fill_between(steps, series.min(0), series.max(0), color="#006c9a", alpha=0.15,
                        linewidth=0, label="Range of policy-seed means")
        ax.plot(steps, series.mean(0), color="#006c9a", label="REINFORCE")
        ax.plot(steps, optimal, color="#252525", linestyle="--", label="Optimal schedule")
        ax.plot(steps, fixed, color="#bb541c", linestyle=":", label="Best constant LR")
        ax.set_xlabel("SGD update")
        ax.spines[["top", "right"]].set_visible(False)
    left.set_ylabel("Learning rate")
    right.set_ylabel("Mean loss per coordinate")
    right.set_yscale("log")
    right.legend(frameon=False, fontsize=8)
    fig.savefig(out / "schedule_comparison.png", dpi=180)
    plt.close(fig)


def experiment(out, updates, batch_size, eval_episodes):
    out.mkdir(exist_ok=False)
    oracle = optimal_schedule()
    constant = np.full(STEPS, best_constant_lr())
    oracle_loss, constant_loss = expected_loss(oracle), expected_loss(constant)
    noise = torch.randn(STEPS, eval_episodes, DIM,
                        generator=torch.Generator().manual_seed(EVAL_SEED))
    with torch.no_grad():
        _, oracle_mc, *_ = rollout(noise, schedule=oracle)
        _, constant_mc, *_ = rollout(noise, schedule=constant)

    rates, losses, per_seed, trajectories = [], [], [], []
    for seed in POLICY_SEEDS:
        pol = train(seed, updates, batch_size)
        with torch.no_grad():
            lr, loss, *_ = rollout(noise, pol=pol)
        rate = lr.double().mean(0).numpy()
        path = loss.double().mean(0).numpy()
        rates.append(rate)
        losses.append(path)
        per_seed.append(dict(
            policy_seed=seed,
            final_loss=float(path[-1]),
            final_loss_mc_se=float(loss[:, -1].double().std() / eval_episodes ** 0.5),
            final_loss_mean_lr_replay=float(expected_loss(rate)[-1]),
            gap_closed=float((constant_loss[-1] - path[-1]) / (constant_loss[-1] - oracle_loss[-1])),
            log_lr_rmse=float(np.sqrt(np.mean(np.log(rate / oracle) ** 2))),
        ))
        print(json.dumps(per_seed[-1]), flush=True)
        for step in range(STEPS + 1):
            trajectories.append(dict(
                policy_seed=seed,
                step=step,
                learned_lr=rate[step - 1] if step else None,
                optimal_lr=oracle[step - 1] if step else None,
                constant_lr=constant[step - 1] if step else None,
                learned_loss=path[step],
                optimal_expected_loss=oracle_loss[step],
                constant_expected_loss=constant_loss[step],
            ))

    write_csv(out / "trajectories.csv", trajectories)
    write_csv(out / "per_seed.csv", per_seed)
    summary = dict(
        device="cpu", dimension=DIM, steps=STEPS, initial_second_moment=Q0,
        noise_std=1, initial_controller_lr=START_LR, lr_bounds=[MIN_LR, MAX_LR],
        batch_size=batch_size, updates_per_seed=updates, policy_seeds=POLICY_SEEDS,
        eval_seed=EVAL_SEED, eval_episodes=eval_episodes,
        optimal_final_expected_loss=float(oracle_loss[-1]),
        optimal_final_loss_mc=float(oracle_mc[:, -1].double().mean()),
        best_constant_lr=float(constant[0]),
        constant_final_expected_loss=float(constant_loss[-1]),
        constant_final_loss_mc=float(constant_mc[:, -1].double().mean()),
        learned_mean_final_loss=float(np.mean([row["final_loss"] for row in per_seed])),
        learned_mean_gap_closed=float(np.mean([row["gap_closed"] for row in per_seed])),
        learned_mean_log_lr_rmse=float(np.mean([row["log_lr_rmse"] for row in per_seed])),
    )
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    plot(out, oracle, constant, np.array(rates), np.array(losses))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "results/noisy_quadratic")
    parser.add_argument("--updates", type=int, default=2000)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--eval-episodes", type=int, default=4096)
    args = parser.parse_args()
    if args.updates < 1 or args.batch_size < 2 or args.batch_size % 2 or args.eval_episodes < 2:
        parser.error("need positive updates, an even batch size >= 2, and >= 2 evaluation episodes")
    if args.out.exists():
        parser.error(f"output directory already exists: {args.out}")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    experiment(args.out, args.updates, args.batch_size, args.eval_episodes)


if __name__ == "__main__":
    main()
