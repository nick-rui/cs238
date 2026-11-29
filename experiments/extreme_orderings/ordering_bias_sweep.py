"""CPU evaluation of a shuffled-to-class-sorted intervention on MNIST."""

import argparse
import csv
import functools
import json
import multiprocessing as mp
import os
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import torch

import generated_eval as gen

ROOT = gen.ROOT
OUT = ROOT / "results/ordering_bias_sweep"
BATCHES, BS, PER_CLASS, CLASSES = gen.g.BATCHES, gen.g.BATCH, gen.g.PER_CLASS, gen.g.CLASSES
BLOCK = PER_CLASS // BS
QUOTAS = (0, 8, 16, 24, 32, 44, 56, 64)
SEEDS = tuple(range(1994000, 1994020))
SMOKE_SEEDS = (1994100, 1994101)
POLICIES = ("warm_extreme", "policy_retrained")
BASELINES = ("cosine_regular", "cosine_extreme", "fixed_regular", "fixed_extreme")
METHODS = POLICIES + BASELINES
REFERENCES = ("initial", "shuffled_step100")
WARMUP_SEED_OFFSET = 10_000_000


@functools.lru_cache(maxsize=256)
def stream(seed, quota):
    """Reserve quota slots for the block's class; shuffle the same remaining bag."""
    if not 0 <= quota <= BS:
        raise ValueError(f"Invalid target-class quota: {quota}")
    if quota in (0, BS):
        return gen.r.extreme.stream(seed, "mixed" if quota == 0 else "class_sorted")[0]
    rng = np.random.default_rng(seed + 700000)
    bags = np.array([rng.choice(q, PER_CLASS, replace=True) for q in gen.b.class_ids])
    digits = rng.permutation(CLASSES)
    # Shuffle occurrence IDs, not example IDs: a draw can appear more than once.
    remaining = rng.permutation(CLASSES * PER_CLASS)
    remaining = remaining[remaining % PER_CLASS >= BLOCK * quota]
    ids = np.empty((BATCHES, BS), dtype=np.int64)
    ids[:, :quota] = bags[digits, : BLOCK * quota].reshape(BATCHES, quota)
    ids[:, quota:] = bags.ravel()[remaining].reshape(BATCHES, BS - quota)
    for row in ids:
        rng.shuffle(row)
    return torch.from_numpy(ids)


def order_name(quota):
    return f"quota_{quota:02d}"


def batches(seed, order):
    return stream(int(seed), int(order.removeprefix("quota_")))


def initialize():
    torch.set_num_threads(1)
    gen.register_baselines()
    gen.b.batches = gen.e.batches = batches


@functools.lru_cache(maxsize=1)
def testset():
    return gen.testset()


def evaluate(job):
    family, quota, method, policy_seed, seeds = job
    run, meta = gen.make_runner(family, method, policy_seed, testset())
    rows = []
    for offset in range(0, len(seeds), 5):
        ss = seeds[offset : offset + 5]
        result = run(ss, [order_name(quota)] * len(ss))
        if tuple(int(r["seed"]) for r in result) != ss:
            raise ValueError("Rollout broke episode pairing")
        rows.extend(dict(quota=quota, dose=quota / BS, family=family, method=method,
                         seed=int(r["seed"]), policy_seed=policy_seed, accuracy=r["accuracy"],
                         failed=r["failed"], checkpoint_update=meta.get("checkpoint", -1))
                    for r in result)
    return job[:4], rows


def reference_params(seeds, reference):
    e = gen.e
    params = e.parameters(seeds)
    if reference == "initial":
        return params
    ids = torch.stack([stream(s + WARMUP_SEED_OFFSET, 0)[:100] for s in seeds])
    for ids_t in ids.unbind(dim=1):
        grads = torch.autograd.grad(e.losses(params, e.x[ids_t], e.y[ids_t]).sum(), params)
        params = [(p.detach() - .1 * g).requires_grad_() for p, g in zip(params, grads)]
    return params


def gradient_noise(job):
    quota, reference, seeds = job
    e = gen.e
    rows = []
    for offset in range(0, len(seeds), 5):
        ss = seeds[offset : offset + 5]
        params = reference_params(ss, reference)
        ids = torch.stack([stream(s, quota) for s in ss])
        freq = torch.nn.functional.one_hot(e.y[ids], CLASSES).double().mean(dim=2)
        kl = (freq * (freq * CLASSES).clamp_min(1e-12).log()).sum(dim=-1).mean(dim=1)

        # Frozen parameters. Accumulate trace(Cov[g]) without storing all gradients.
        total = [torch.zeros_like(p, dtype=torch.float64) for p in params]
        norm_sq = torch.zeros(len(ss), dtype=torch.float64)
        adjacent = []
        previous = None
        for ids_t in ids.unbind(dim=1):
            grad = [g.double() for g in torch.autograd.grad(
                e.losses(params, e.x[ids_t], e.y[ids_t]).sum(), params)]
            for acc, g in zip(total, grad):
                acc.add_(g)
            norm_sq += e.dot(grad, grad)
            if previous is not None:
                adjacent.append(e.cosine(previous, grad))
            previous = grad
        mean_norm_sq = e.dot(total, total) / BATCHES**2
        variance = (norm_sq - BATCHES * mean_norm_sq) / (BATCHES - 1)
        cos = torch.stack(adjacent)
        boundary = torch.arange(1, BATCHES) % BLOCK == 0
        for i, seed in enumerate(ss):
            rows.append(dict(quota=quota, dose=quota / BS, reference=reference, seed=seed,
                             mean_batch_label_kl=float(kl[i]), gradient_variance=float(variance[i]),
                             gradient_mean_sq_norm=float(mean_norm_sq[i]),
                             consecutive_gradient_cosine=float(cos[:, i].mean()),
                             within_block_gradient_cosine=float(cos[~boundary, i].mean()),
                             boundary_gradient_cosine=float(cos[boundary, i].mean())))
    return job[:2], rows


def write_rows(path, rows):
    with path.open("x", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run(out, workers, smoke):
    if gen.e.DATASET != "mnist":
        raise ValueError("The checkpoints and tuning results require MNIST")
    seeds = SMOKE_SEEDS if smoke else SEEDS
    quotas = (0, 24, 64) if smoke else QUOTAS
    policy_seeds = (338,) if smoke else gen.POLICY_SEEDS
    used = set().union(*gen.used_seed_pools().values(), range(1986000, 1987000))
    if set(seeds) & used:
        raise ValueError("Evaluation overlaps a prior episode seed pool")
    out.mkdir(parents=True, exist_ok=False)
    with (out / "design.json").open("x") as f:
        json.dump(dict(quotas=quotas, seeds=seeds, policy_seeds=policy_seeds,
                       families=gen.FAMILIES, methods=METHODS, references=REFERENCES,
                       accelerator="cpu", torch_threads_per_worker=1,
                       torch_version=torch.__version__, numpy_version=np.__version__,
                       smoke=smoke), f, indent=2)
        f.write("\n")

    eval_jobs = [(family, q, method, ps, seeds) for family in gen.FAMILIES for q in quotas
                 for method in METHODS for ps in (policy_seeds if method in POLICIES else (-1,))]
    noise_jobs = [(q, ref, seeds) for q in quotas for ref in REFERENCES]
    with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("fork"),
                             initializer=initialize) as pool:
        jobs = {pool.submit(evaluate, j): "evaluation" for j in eval_jobs}
        jobs.update({pool.submit(gradient_noise, j): "gradient_noise" for j in noise_jobs})
        grouped = {"evaluation": [], "gradient_noise": []}
        for future in as_completed(jobs):
            key, rows = future.result()
            grouped[jobs[future]].append((key, rows))
            print(*key, flush=True)
    for kind, chunks in grouped.items():
        write_rows(out / f"{kind}.csv", [row for _, rows in sorted(chunks) for row in rows])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1))
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if args.smoke and args.out == OUT:
        parser.error("Pass a separate --out for smoke tests")
    run(args.out, args.workers, args.smoke)


if __name__ == "__main__":
    main()
