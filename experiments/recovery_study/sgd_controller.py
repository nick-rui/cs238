"""Dataset-independent SGD policy and REINFORCE primitives."""

import math

import torch
from torch import nn


def policy(kind, seed, warm=None):
    with torch.random.fork_rng():
        torch.manual_seed(seed)
        inputs = 6 if kind == "no_feedback" else 9
        outputs = {"lr_only": 1, "fixed_memory": 2}.get(kind, 3)
        p = nn.Sequential(nn.Linear(inputs, 16), nn.Tanh(), nn.Linear(16, outputs))
        nn.init.zeros_(p[-1].weight)
        nn.init.zeros_(p[-1].bias)
        if warm is not None:
            _, mom, wd = warm_settings(warm)
            # Relative lr keeps bias zero; clipped inverse tanh handles boundaries.
            targets = [2 * mom / 0.95 - 1, (math.log10(wd) + 6) / 2 - 1]
            with torch.no_grad():
                for i, target in enumerate(targets, 1):
                    p[-1].bias[i] = math.atanh(max(-math.tanh(3), min(math.tanh(3), target)))
    return p


def warm_settings(config):
    return (max(0.001, min(0.3, config["lr"])),
            max(0.0, min(0.95, config["momentum"])),
            max(1e-6, min(0.01, config["weight_decay"])))


def policy_action(pol, obs, training):
    mu = pol(obs.detach())
    dist = torch.distributions.Normal(mu, torch.full_like(mu, 0.5))
    raw = dist.sample() if training else mu.detach()
    return raw.detach().tanh(), dist.log_prob(raw).sum(1)


def update_lr(lr, action):
    return (lr * 2 ** action).clamp(0.001, 0.3)


def reinforce_step(pol, opt, logp, rewards, partners):
    returns = rewards.flip(1).cumsum(1).flip(1)
    adv = returns - returns[partners]
    opt.zero_grad()
    (-(logp * adv.detach()).mean()).backward()
    assert all(torch.isfinite(q.grad).all() for q in pol.parameters())
    nn.utils.clip_grad_norm_(pol.parameters(), 1)
    opt.step()
