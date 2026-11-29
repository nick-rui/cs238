"""Recurrent (GRU) vs feedforward warm-start optimizer controllers on regular and extreme suites.

Trains a small single-layer GRUCell(inputs, 16) + Linear(16, outputs) policy
warm-started from the same tuned fixed configurations as the existing
feedforward warm-start policies (`results/warm_start` for regular,
`results/extreme_warm_start` for extreme), using the exact same training loops,
episode seeds, update count (500 x 8), development checkpoint selection, and
paired five-seed protocol (seeds 338-342).

Evaluates all three comparators (`fixed`, `warm_ff`, `warm_gru`) fresh in this
environment on the exact same test seeds and orderings so comparisons are never
confounded by cross-machine float32 drift.
"""

import argparse
import concurrent.futures
import csv
import gzip
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path
from statistics import mean, stdev

import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results/recurrent_policy"
FAMILIES = ("SGD", "Adam", "AdamW", "RMSprop")
JOB_ORDER = ("Adam", "AdamW", "RMSprop", "SGD")  # slowest first
SEEDS = tuple(range(338, 343))
VARIANTS = ("fixed", "warm_ff", "warm_gru")
SUITES = ("regular", "extreme")
CHECKS = (0, 25, 50, 100, 200, 300, 400, 500)


def load_engines(suite):
    """Import engine modules; only import extreme_orderings when suite=='extreme'
    because extreme_orderings/run.py monkey-patches b.stream / b.batches / e.batches."""
    sys.path.insert(0, str(ROOT / "experiments/optimizer_families"))
    import family_engine as f  # noqa: E402

    b, e = f.base, f.e
    if suite == "extreme":
        sys.path.insert(0, str(ROOT / "experiments/extreme_orderings"))
        import retrain as r  # noqa: E402

        return e, f, b, r
    return e, f, b, None


def regular_config(family):
    if family == "SGD":
        return json.loads((ROOT / "results/recovery_study/baseline_configs.json").read_text())[family]
    return json.loads((ROOT / f"results/optimizer_families/{family}_baseline.json").read_text())["config"]


def extreme_config(family):
    return json.loads((ROOT / f"results/extreme_retrained/{family}_baseline.json").read_text())["config"]


def warm_config(suite, family):
    return regular_config(family) if suite == "regular" else extreme_config(family)


class GRUPolicy(nn.Module):
    """Small recurrent controller: GRUCell(inputs, 16) -> Linear(16, outputs).

    Matches the feedforward policy's hidden width (16) and zero-initialized
    output head with inverse-tanh warm-start biases so update 0 reproduces the
    exact same initial action as the warm-started feedforward policy.
    """

    def __init__(self, inputs, outputs, hidden_size=16):
        super().__init__()
        self.inputs = inputs
        self.outputs = outputs
        self.hidden_size = hidden_size
        self.gru = nn.GRUCell(inputs, hidden_size)
        self.head = nn.Linear(hidden_size, outputs)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)
        self._h = None

    def reset(self):
        self._h = None

    def forward(self, obs):
        if self._h is None:
            self._h = obs.new_zeros(obs.shape[0], self.hidden_size)
        self._h = self.gru(obs, self._h)
        return self.head(self._h)


def make_gru_policy(family, seed, warm, e, f, hidden_size=16):
    with torch.random.fork_rng():
        torch.manual_seed(seed)
        inputs = 9 if family == "SGD" else 10
        outputs = 3 if family == "SGD" else 4
        pol = GRUPolicy(inputs, outputs, hidden_size=hidden_size)
        with torch.no_grad():
            if family == "SGD":
                if warm is not None:
                    _, mom, wd = e.warm_settings(warm)
                    targets = [2 * mom / 0.95 - 1, (math.log10(wd) + 6) / 2 - 1]
                    for i, target in enumerate(targets, 1):
                        pol.head.bias[i] = math.atanh(max(-math.tanh(3), min(math.tanh(3), target)))
            else:
                _, moment, decay = f.INIT[family]
                pol.head.bias[1] = math.atanh(2 * moment / 0.95 - 1)
                pol.head.bias[2] = math.atanh(2 * (-math.log10(1 - decay) - 1) / 3 - 1)
                if warm is not None:
                    _, moment, decay, wd = f.warm_settings(warm)
                    targets = [
                        2 * moment / 0.95 - 1,
                        2 * (-math.log10(1 - decay) - 1) / 3 - 1,
                        2 * math.log1p(wd / 1e-6) / math.log(10001) - 1,
                    ]
                    for i, target in enumerate(targets, 1):
                        pol.head.bias[i] = math.atanh(max(-math.tanh(3), min(math.tanh(3), target)))
    return pol


def make_ff_policy(family, seed, e, f):
    return e.policy("gradient", seed) if family == "SGD" else f.policy(family, "gradient", seed)


def rollout_once(family, seeds, orders, e, f, b, pol=None, warm=None, fixed=None,
                 training=False, evaluation=None, trace=False):
    if pol is not None and hasattr(pol, "reset"):
        pol.reset()
    try:
        if family == "SGD":
            if fixed is not None:
                pairs = [b.baseline(fixed, s, o, evaluation, trace) for s, o in zip(seeds, orders)]
                return [p[0] for p in pairs], [t for p in pairs for t in p[1]], None, None
            rows, tr, lp, rw, _ = e.rollout(
                pol, "gradient", seeds, orders,
                training=training, evaluation=evaluation, trace=trace, warm=warm,
            )
            return rows, tr, lp, rw
        return f.rollout(
            family, "gradient", seeds, orders, pol=pol,
            training=training, evaluation=evaluation, trace=trace, fixed=fixed, warm=warm,
        )
    finally:
        if pol is not None and hasattr(pol, "reset"):
            pol.reset()


def writegzip(path, rows):
    with gzip.open(path, "wt") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        writer.writeheader()
        writer.writerows(rows)


def train_one(suite, family, seed, out, updates=500):
    e, f, b, r = load_engines(suite)
    torch.set_num_threads(1)
    folder = out / suite / f"{family}_gru_{seed}"
    folder.mkdir(parents=True, exist_ok=True)
    if (folder / "done.json").exists():
        return

    c = warm_config(suite, family)
    dev_seeds = b.DEVSEEDS if suite == "regular" else r.DEVSEEDS
    dev_orders = b.DEVORDERS if suite == "regular" else r.DEVORDERS

    torch.manual_seed(seed)
    pol = make_gru_policy(family, seed, c, e, f)
    opt = torch.optim.Adam(pol.parameters(), lr=0.003)
    training_rows = []
    dev_rows = []
    best = math.inf
    start = time.perf_counter()

    for update in range(updates + 1):
        if update in CHECKS or update == updates:
            rr = []
            for st in range(0, 16, 8):
                chunk, *_ = rollout_once(
                    family, dev_seeds[st:st + 8], dev_orders[st:st + 8],
                    e, f, b, pol=pol, warm=c, evaluation=(e.xd, e.yd),
                )
                rr += chunk
            value = float(np.mean([b.score(row) for row in rr]))
            for row in rr:
                row.update(update=update, suite=suite, family=family, kind="gru", policy_seed=seed)
            dev_rows += rr
            state = dict(
                policy=pol.state_dict(),
                update=update,
                suite=suite,
                family=family,
                kind="gru",
                hidden_size=pol.hidden_size,
                seed=seed,
                warm_config=c,
            )
            torch.save(state, folder / f"checkpoint_{update}.pt")
            if value < best:
                best = value
                torch.save(state, folder / "best.pt")
            e.writecsv(folder / "development.csv", dev_rows)
            print(
                json.dumps(dict(
                    job=f"{suite}/{folder.name}",
                    update=update,
                    score=value,
                    accuracy=float(np.mean([row["accuracy"] for row in rr])),
                    seconds=round(time.perf_counter() - start, 1),
                )),
                flush=True,
            )
        if update == updates:
            break

        if suite == "regular":
            ep_seeds = [5000000 + seed * 10000 + update * 8 + i for i in range(8)]
            ep_orders = b.TRAIN * 2
        else:
            ep_seeds = [r.train_seed(seed, update, i) for i in range(8)]
            ep_orders = r.training_orders(update)

        rr, _, logp, rewards = rollout_once(
            family, ep_seeds, ep_orders, e, f, b, pol=pol, warm=c, training=True,
        )
        returns = rewards.flip(1).cumsum(1).flip(1)
        adv = returns - returns[torch.tensor([4, 5, 6, 7, 0, 1, 2, 3])]
        opt.zero_grad()
        (-(logp * adv.detach()).mean()).backward()
        assert all(torch.isfinite(q.grad).all() for q in pol.parameters())
        nn.utils.clip_grad_norm_(pol.parameters(), 1)
        opt.step()

        for row in rr:
            training_rows.append(dict(
                update=update + 1,
                seed=row["seed"],
                order=row["order"],
                reward=row["return_value"],
                failed=row["failed"],
            ))

    e.writecsv(folder / "training.csv", training_rows)
    (folder / "done.json").write_text(json.dumps(dict(
        suite=suite,
        family=family,
        policy_seed=seed,
        architecture="GRUCell(inputs,16)+Linear(16,outputs)",
        parameters=sum(p.numel() for p in pol.parameters()),
        updates=updates,
        episodes=updates * 8,
        threads=torch.get_num_threads(),
        seconds=time.perf_counter() - start,
        failed=sum(row["failed"] for row in training_rows),
        warm_config=c,
    ), indent=2))


def checkpoint_path(suite, family, variant, seed, out):
    if variant == "warm_gru":
        return out / suite / f"{family}_gru_{seed}" / "best.pt"
    if variant == "warm_ff":
        if suite == "regular":
            sub = f"SGD/gradient_{seed}" if family == "SGD" else f"{family}_gradient_{seed}"
            return ROOT / "results/warm_start" / sub / "best.pt"
        return ROOT / "results/extreme_warm_start" / f"{family}_gradient_{seed}" / "best.pt"
    raise ValueError(variant)


def evaluate_one(suite, family, variant, seed, out, test_seed_limit=None):
    e, f, b, r = load_engines(suite)
    torch.set_num_threads(1)
    folder = out / suite / "evaluation"
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{family}_{variant}_{seed}.csv"
    if path.exists():
        return

    orders = list(b.ORDERS if suite == "regular" else r.ORDERS)
    test_seeds = list(b.TESTSEEDS if suite == "regular" else r.SEEDS)
    if test_seed_limit is not None:
        test_seeds = test_seeds[:test_seed_limit]

    test = e.MNIST(str(e.DATA_DIR), train=False, download=False)
    testset = (test.data.reshape(-1, 784).float() / 255, test.targets)
    c = warm_config(suite, family)

    pol, update, fixed, warm = None, -1, None, None
    if variant == "fixed":
        fixed = c
    else:
        saved = torch.load(checkpoint_path(suite, family, variant, seed, out), weights_only=True)
        update = saved["update"]
        if variant == "warm_ff":
            pol = make_ff_policy(family, seed, e, f)
        else:
            pol = make_gru_policy(family, seed, c, e, f, hidden_size=saved.get("hidden_size", 16))
        pol.load_state_dict(saved["policy"])
        pol.eval()
        warm = c

    rows, traces = [], []
    start = time.time()
    for order in orders:
        for st in range(0, len(test_seeds), 4):
            ss = test_seeds[st:st + 4]
            rr, tr, *_ = rollout_once(
                family, ss, [order] * len(ss), e, f, b,
                pol=pol, warm=warm, fixed=fixed,
                evaluation=testset, trace=(variant == "warm_gru"),
            )
            for row in rr:
                row.update(
                    suite=suite, family=family, variant=variant,
                    policy_seed=seed, checkpoint=update, threads=1,
                )
            for t_row in tr:
                t_row.update(suite=suite, family=family, variant=variant, policy_seed=seed)
            rows += rr
            traces += tr

    assert len(rows) == len(orders) * len(test_seeds)
    if variant == "warm_gru":
        writegzip(folder / f"{family}_{variant}_{seed}_traces.csv.gz", traces)
    tmp = path.with_suffix(".tmp")
    e.writecsv(tmp, rows)
    tmp.replace(path)
    print(json.dumps(dict(
        suite=suite, family=family, variant=variant,
        policy_seed=seed, seconds=round(time.time() - start, 1),
    )), flush=True)


def read_csv(path):
    with Path(path).open(newline="") as handle:
        return list(csv.DictReader(handle))


def suite_orders(suite):
    if suite == "regular":
        return [
            "mixed", "single_early", "single_middle", "single_late",
            "pair_long", "two_shocks", "repeat_same", "three_shocks", "ramp", "rapid",
        ]
    return [
        "mixed", "single_max", "single_late", "pair_max",
        "half_block", "staircase", "class_sorted", "alternating_halves",
    ]


def suite_test_seeds(suite, limit=None):
    seeds = list(range(1900000, 1900020)) if suite == "regular" else list(range(1920000, 1920020))
    return seeds[:limit] if limit is not None else seeds


def write_csv(path, rows):
    with Path(path).open("w", newline="") as handle:
        fields = list(dict.fromkeys(k for r in rows for k in r))
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def paired_bootstrap_ci(seed_diffs, n_boot=10000, rng_seed=238):
    """Bootstrap over policy seeds (if available) and return (lo, hi) 95% CI on mean."""
    arr = np.asarray(seed_diffs, dtype=float)
    rng = np.random.default_rng(rng_seed)
    idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
    means = arr[idx].mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def hierarchical_bootstrap_ci(gru_mat, ref_mat, n_boot=10000, rng_seed=238):
    """Two-stage paired hierarchical bootstrap over (policy_seeds x test_seeds).
    gru_mat and ref_mat have shape (n_policy_seeds, n_test_seeds), averaged across orders.
    """
    diff = np.asarray(gru_mat, dtype=float) - np.asarray(ref_mat, dtype=float)
    n_p, n_t = diff.shape
    rng = np.random.default_rng(rng_seed)
    p_idx = rng.integers(0, n_p, size=(n_boot, n_p))
    t_idx = rng.integers(0, n_t, size=(n_boot, n_t))
    sampled = diff[p_idx[:, :, None], t_idx[:, None, :]].mean(axis=(1, 2))
    return float(np.percentile(sampled, 2.5)), float(np.percentile(sampled, 97.5))


def analyze(out, suites=SUITES, test_seed_limit=None):
    scores, summary, comparisons, training, drift_rows = [], [], [], [], []
    md_lines = ["# Recurrent (GRU) vs Feedforward Warm-Start Policy Results", ""]

    for suite in suites:
        orders = suite_orders(suite)
        test_seeds = suite_test_seeds(suite, test_seed_limit)
        data = {}
        for family in FAMILIES:
            for variant in VARIANTS:
                for s in ([-1] if variant == "fixed" else SEEDS):
                    rows = read_csv(out / suite / "evaluation" / f"{family}_{variant}_{s}.csv")
                    index = {(row["order"], int(row["seed"])): row for row in rows}
                    assert len(index) == len(rows) == len(orders) * len(test_seeds)
                    data[family, variant, s] = index

        # Drift check against committed warm_start / extreme_warm_start evaluations
        for family in FAMILIES:
            for variant in ("fixed", "warm_ff"):
                for s in ([-1] if variant == "fixed" else SEEDS):
                    fresh = data[family, variant, s]
                    if suite == "regular":
                        src = ROOT / f"results/warm_start/{family}_regular_evaluation.csv"
                        vname = "fixed" if variant == "fixed" else "warm"
                        saved = {
                            (row["order"], int(row["seed"])): row
                            for row in read_csv(src)
                            if row["variant"] == vname and int(row["policy_seed"]) == s
                        }
                    else:
                        vname = "fixed_retuned" if variant == "fixed" else "warm_extreme"
                        src = ROOT / f"results/extreme_warm_start/evaluation/{family}_{vname}_{s}.csv"
                        saved = {(row["order"], int(row["seed"])): row for row in read_csv(src)}
                    diffs = [abs(float(fresh[k]["accuracy"]) - float(saved[k]["accuracy"])) for k in fresh]
                    drift_rows.append(dict(
                        suite=suite, family=family, variant=variant, policy_seed=s,
                        source=str(src.relative_to(ROOT)),
                        max_abs_accuracy=max(diffs), mean_abs_accuracy=mean(diffs),
                        exact_episodes=sum(d == 0 for d in diffs), episodes=len(diffs),
                    ))

        scopes = {
            "biased": [o for o in orders if o != "mixed"],
            "mixed": ["mixed"],
            "all": list(orders),
        }
        scopes.update({o: [o] for o in orders if o != "mixed"})

        for family in FAMILIES:
            for scope, sc_orders in scopes.items():
                seed_acc = {}
                seed_test_mat = {}
                for variant in VARIANTS:
                    v_seeds = [-1] if variant == "fixed" else list(SEEDS)
                    values = {}
                    mat = []
                    failures = 0
                    for s in v_seeds:
                        per_t = [
                            mean(float(data[family, variant, s][o, t]["accuracy"]) for o in sc_orders)
                            for t in test_seeds
                        ]
                        values[s] = mean(per_t)
                        mat.append(per_t)
                        failures += sum(
                            data[family, variant, s][o, t]["failed"] == "True"
                            for o in sc_orders for t in test_seeds
                        )
                    seed_acc[variant] = values
                    seed_test_mat[variant] = np.asarray(mat, dtype=float)
                    for s, v in values.items():
                        scores.append(dict(
                            suite=suite, family=family, scope=scope,
                            variant=variant, policy_seed=s, accuracy=v,
                        ))
                    vs = list(values.values())
                    summary.append(dict(
                        suite=suite, family=family, scope=scope, variant=variant,
                        mean=mean(vs), sd=stdev(vs) if len(vs) > 1 else 0.0,
                        min=min(vs), max=max(vs),
                        policy_seeds=len(vs), failures=failures,
                        episodes=len(vs) * len(sc_orders) * len(test_seeds),
                    ))

                for control in ("fixed", "warm_ff"):
                    deltas = [
                        seed_acc["warm_gru"][s] - seed_acc[control][-1 if control == "fixed" else s]
                        for s in SEEDS
                    ]
                    ref_mat = (
                        np.repeat(seed_test_mat["fixed"], len(SEEDS), axis=0)
                        if control == "fixed"
                        else seed_test_mat[control]
                    )
                    ci_lo, ci_hi = hierarchical_bootstrap_ci(seed_test_mat["warm_gru"], ref_mat)
                    comparisons.append(dict(
                        suite=suite, family=family, scope=scope,
                        comparison=f"warm_gru-{control}",
                        mean_difference=mean(deltas),
                        sd=stdev(deltas) if len(deltas) > 1 else 0.0,
                        ci95_lo=ci_lo, ci95_hi=ci_hi,
                        min=min(deltas), max=max(deltas),
                        wins=sum(d > 0 for d in deltas), seeds=len(deltas),
                        **{f"seed_{s}": d for s, d in zip(SEEDS, deltas)},
                    ))

        # Training summary
        for family in FAMILIES:
            for s in SEEDS:
                folder = out / suite / f"{family}_gru_{s}"
                done = json.loads((folder / "done.json").read_text())
                best = torch.load(folder / "best.pt", weights_only=True)["update"]
                training.append(dict(
                    suite=suite, family=family, policy_seed=s,
                    best_update=best, seconds=done["seconds"],
                    training_failures=done["failed"],
                    parameters=done["parameters"], threads=done["threads"],
                ))

        # Format markdown tables for this suite
        sum_idx = {(r["suite"], r["family"], r["scope"], r["variant"]): r for r in summary}
        cmp_idx = {(r["suite"], r["family"], r["scope"], r["comparison"]): r for r in comparisons}

        suite_title = "Regular Suite (9 biased + mixed)" if suite == "regular" else "Extreme Suite (7 biased + mixed)"
        md_lines.append(f"## {suite_title}")
        md_lines.append("")
        for sc_key, sc_label in [("biased", "Biased orderings"), ("mixed", "Mixed (shuffled)"), ("all", "All orderings")]:
            md_lines.append(f"### {sc_label}")
            md_lines.append("")
            md_lines.append("| Optimizer | Fixed (%) | Warm FF (%) | **Warm GRU (%)** | GRU − FF (pp, 95% CI, wins) | GRU − Fixed (pp, wins) |")
            md_lines.append("|---|---:|---:|---:|---:|---:|")
            for fam in FAMILIES:
                sf = sum_idx[suite, fam, sc_key, "fixed"]
                sff = sum_idx[suite, fam, sc_key, "warm_ff"]
                sg = sum_idx[suite, fam, sc_key, "warm_gru"]
                cff = cmp_idx[suite, fam, sc_key, "warm_gru-warm_ff"]
                cfx = cmp_idx[suite, fam, sc_key, "warm_gru-fixed"]
                md_lines.append(
                    f"| {fam} | {100*sf['mean']:.2f} "
                    f"| {100*sff['mean']:.2f} ± {100*sff['sd']:.2f} "
                    f"| **{100*sg['mean']:.2f} ± {100*sg['sd']:.2f}** "
                    f"| {100*cff['mean_difference']:+.2f} [{100*cff['ci95_lo']:+.2f}, {100*cff['ci95_hi']:+.2f}] ({cff['wins']}/{cff['seeds']}) "
                    f"| {100*cfx['mean_difference']:+.2f} ({cfx['wins']}/{cfx['seeds']}) |"
                )
            md_lines.append("")

        md_lines.append("### Per-ordering breakdown (GRU − FF in pp, wins/5)")
        md_lines.append("")
        for fam in FAMILIES:
            md_lines.append(f"**{fam}**")
            md_lines.append("")
            md_lines.append("| Ordering | Fixed (%) | Warm FF (%) | Warm GRU (%) | GRU − FF (pp) | GRU − Fixed (pp) |")
            md_lines.append("|---|---:|---:|---:|---:|---:|")
            for o in orders:
                sf = sum_idx[suite, fam, o, "fixed"]
                sff = sum_idx[suite, fam, o, "warm_ff"]
                sg = sum_idx[suite, fam, o, "warm_gru"]
                cff = cmp_idx[suite, fam, o, "warm_gru-warm_ff"]
                cfx = cmp_idx[suite, fam, o, "warm_gru-fixed"]
                md_lines.append(
                    f"| {o} | {100*sf['mean']:.2f} | {100*sff['mean']:.2f} | {100*sg['mean']:.2f} "
                    f"| {100*cff['mean_difference']:+.2f} ({cff['wins']}/{cff['seeds']}) "
                    f"| {100*cfx['mean_difference']:+.2f} ({cfx['wins']}/{cfx['seeds']}) |"
                )
            md_lines.append("")

    write_csv(out / "policy_seed_scores.csv", scores)
    write_csv(out / "summary.csv", summary)
    write_csv(out / "comparisons.csv", comparisons)
    write_csv(out / "training_summary.csv", training)
    write_csv(out / "drift.csv", drift_rows)
    (out / "tables.md").write_text("\n".join(md_lines) + "\n")
    for row in comparisons:
        if row["scope"] in ("biased", "mixed", "all"):
            print(json.dumps({
                k: round(row[k], 5) if isinstance(row[k], float) else row[k]
                for k in ("suite", "family", "scope", "comparison", "mean_difference", "sd", "ci95_lo", "ci95_hi", "wins")
            }))


def write_design(out, suites, smoke):
    (out / "design.json").write_text(json.dumps(dict(
        smoke=smoke,
        suites=list(suites),
        families=list(FAMILIES),
        policy_seeds=list(SEEDS),
        architecture="GRUPolicy: nn.GRUCell(inputs, 16) -> nn.Linear(16, outputs); hidden state reset to zeros at start of each 40-step episode",
        parameter_counts={"SGD": 1347, "Adam": 1412, "AdamW": 1412, "RMSprop": 1412},
        feedforward_parameter_counts={"SGD": 211, "Adam": 244, "AdamW": 244, "RMSprop": 244},
        initialization="Zero output-head weights; output-head biases set via exact same warm_settings inverse-tanh path as warm_start / extreme_warm_start",
        warm_configs={
            "regular": {fam: regular_config(fam) for fam in FAMILIES},
            "extreme": {fam: extreme_config(fam) for fam in FAMILIES},
        },
        training="500 updates x 8 episodes (full 40-step BPTT through GRUCell), Adam lr 0.003, grad clip 1, paired i/i+4 baseline; identical episode seeds and ordering schedules to warm_start (regular) and extreme_warm_start (extreme)",
        selection="Minimum mean b.score on suite development episodes at updates 0,25,50,100,...,500; no test feedback",
        comparators={
            "fixed": "Regular-tuned (regular suite) or extreme-retuned (extreme suite) fixed config, re-evaluated fresh here",
            "warm_ff": "Existing feedforward warm-start policies (results/warm_start for regular, results/extreme_warm_start for extreme), re-evaluated fresh here",
            "warm_gru": "New recurrent (GRU) warm-start policies trained here",
        },
        evaluation="All comparators re-evaluated fresh on this CPU, 1 torch thread, batches of 4 test seeds; failed episodes kept",
    ), indent=2))


def launch(out, suites, workers, smoke):
    # Ensure MNIST is downloaded once before launching parallel workers
    e, _, _, _ = load_engines("regular")
    e.MNIST(str(e.DATA_DIR), train=True, download=True)
    e.MNIST(str(e.DATA_DIR), train=False, download=True)

    logs = out / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
    extra = ["--smoke"] if smoke else []

    def job(args):
        name = "_".join(a for a in args if not a.startswith("--"))
        with (logs / f"{name}.log").open("a") as log:
            subprocess.run(
                [sys.executable, __file__, *args, *extra],
                cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=True, env=env,
            )
        print("COMPLETED", name, time.strftime("%H:%M:%S"), flush=True)

    trains = [
        ["train", "--suite", su, "--family", fam, "--seed", str(s)]
        for su in suites for fam in JOB_ORDER for s in SEEDS
    ]
    comp_evals = [
        ["evaluate", "--suite", su, "--family", fam, "--variant", v, "--seed", str(s)]
        for su in suites for fam in JOB_ORDER
        for v in ("fixed", "warm_ff")
        for s in ([-1] if v == "fixed" else SEEDS)
    ]
    gru_evals = [
        ["evaluate", "--suite", su, "--family", fam, "--variant", "warm_gru", "--seed", str(s)]
        for su in suites for fam in JOB_ORDER for s in SEEDS
    ]

    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(job, a) for a in trains + comp_evals]
        for fut in futures:
            fut.result()
        eval_futures = [pool.submit(job, a) for a in gru_evals]
        for fut in eval_futures:
            fut.result()

    suite_arg = suites[0] if len(suites) == 1 else "all"
    subprocess.run(
        [sys.executable, __file__, "analyze", "--suite", suite_arg, *extra],
        cwd=ROOT, check=True, env=env,
    )
    print("EXPERIMENT COMPLETE", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["train", "evaluate", "analyze", "launch"])
    parser.add_argument("--suite", choices=["regular", "extreme", "all"], default="all")
    parser.add_argument("--family", choices=FAMILIES)
    parser.add_argument("--seed", type=int, choices=(-1, *SEEDS))
    parser.add_argument("--variant", choices=VARIANTS)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--smoke", action="store_true", help="2 updates, 4 test seeds, separate smoke/ dir")
    args = parser.parse_args()

    torch.set_num_threads(1)
    out = OUT / "smoke" if args.smoke else OUT
    out.mkdir(parents=True, exist_ok=True)
    updates = 2 if args.smoke else 500
    test_limit = 4 if args.smoke else None
    suites = SUITES if args.suite == "all" else (args.suite,)

    if args.mode == "train":
        if args.suite == "all" or args.family is None or args.seed not in SEEDS:
            parser.error("train needs --suite {regular,extreme}, --family, and --seed in 338-342")
        train_one(args.suite, args.family, args.seed, out, updates=updates)
    elif args.mode == "evaluate":
        if args.suite == "all" or args.family is None or args.variant is None or args.seed is None:
            parser.error("evaluate needs --suite {regular,extreme}, --family, --variant, and --seed")
        if (args.seed == -1) != (args.variant == "fixed"):
            parser.error("fixed uses --seed -1; policies use 338-342")
        evaluate_one(args.suite, args.family, args.variant, args.seed, out, test_seed_limit=test_limit)
    elif args.mode == "analyze":
        analyze(out, suites=suites, test_seed_limit=test_limit)
    else:
        write_design(out, suites, args.smoke)
        launch(out, suites, args.workers, args.smoke)
