"""Synchronous PPO-Clip with a single return stream for all decision types."""

from dataclasses import dataclass

import numpy as np
import torch
from torch import Tensor
from torch.distributions import Categorical

from . import parallel
from .experiment import Config, slots
from .model import Observation, Policy, collate
from .simulator import Games


@dataclass
class Rollout:
    observations: list[Observation]
    actions: Tensor
    old_logp: Tensor
    advantages: Tensor
    returns: Tensor
    stats: dict


def gae(
    rewards: Tensor, ends: Tensor, values: Tensor, bootstrap: Tensor, gamma: float, lam: float
) -> tuple[Tensor, Tensor]:
    """[time, lanes]. Never propagate a reset state's value or advantage across a terminal."""
    advantages = torch.empty_like(values)
    carry = torch.zeros_like(bootstrap)
    following = bootstrap
    for t in reversed(range(len(values))):
        discount = gamma * (~ends[t]).to(values.dtype)
        delta = rewards[t] + discount * following - values[t]
        carry = delta + discount * lam * carry
        advantages[t] = carry
        following = values[t]
    return advantages, advantages + values


@torch.no_grad()
def collect(
    config: Config, policy: Policy, games: Games, levels: np.ndarray, device: torch.device
) -> Rollout:
    """Collect a whole number of six-chunk groups under one frozen policy."""
    policy.eval()
    active = games.activate(slots(config, levels))
    stats = {
        "floors": 0,
        "elites": 0,
        "bosses": 0,
        "wins": 0,
        "episodes": 0,
        "episode_floors": 0,
        "episode_decisions": 0,
        "reward_cents": 0,
        "stalemates": 0,
        "single_option_decisions": 0,
    }
    rows, actions, logps, values, rewards, ends = [], [], [], [], [], []
    for _ in range(config.horizon):
        current = games.observe(active)
        logits, value = policy(collate(current, device))
        dist = Categorical(logits=logits, validate_args=False)
        action = dist.sample()
        reward, done = games.step(active, action.tolist(), stats)
        stats["reward_cents"] += round(100 * sum(reward))
        rows.extend(current)
        actions.append(action)
        logps.append(dist.log_prob(action))
        values.append(value)
        rewards.append(reward)
        ends.append(done)
    _, bootstrap = policy(collate(games.observe(active), device))
    advantages, returns = gae(
        torch.tensor(rewards, device=device),
        torch.tensor(ends, device=device),
        torch.stack(values),
        bootstrap,
        config.gamma,
        config.gae_lambda,
    )
    return Rollout(
        rows,
        torch.cat(actions),
        torch.cat(logps),
        advantages.flatten(),
        returns.flatten(),
        stats,
    )


def optimize(
    config: Config, model: torch.nn.Module, optimizer: torch.optim.Optimizer, rollout: Rollout
) -> dict:
    model.train()
    n = len(rollout.observations)
    device = rollout.actions.device
    adv = rollout.advantages
    replicas = parallel.size()
    # Equal-sized local batches. Normalize across the global rollout, including other ranks.
    mean = parallel.total(adv.mean()) / replicas
    variance = parallel.total((adv - mean).square().mean()) / replicas
    adv = (adv - mean) / (variance.sqrt() + 1e-8)
    total = torch.zeros(4, device=device)
    optimized = 0
    kl_at_stop = None
    for _ in range(config.epochs):
        order = torch.randperm(n, device="cpu")
        for indices in order.split(config.minibatch // replicas):
            minibatch = [rollout.observations[i] for i in indices.tolist()]
            idx = indices.to(device)
            logits, values = model(collate(minibatch, device))
            dist = Categorical(logits=logits, validate_args=False)
            log_ratio = dist.log_prob(rollout.actions[idx]) - rollout.old_logp[idx]
            ratio = log_ratio.exp()
            approx_kl = parallel.total((ratio - 1 - log_ratio).mean().detach()) / replicas
            if approx_kl.item() > config.target_kl:
                kl_at_stop = approx_kl.item()
                break
            clipped = ratio.clamp(1 - config.clip, 1 + config.clip)
            actor = -torch.minimum(ratio * adv[idx], clipped * adv[idx]).mean()
            critic = (values - rollout.returns[idx]).square().mean()
            entropy = dist.entropy().mean()
            loss = actor + config.value_coef * critic - config.entropy_coef * entropy

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), config.max_norm, error_if_nonfinite=True
            )
            optimizer.step()
            total += torch.stack((actor, critic, entropy, approx_kl)).detach() * len(indices)
            optimized += len(indices)
        if kl_at_stop is not None:
            break
    if optimized == 0:
        raise RuntimeError("behavior and learner disagree before the first PPO update")
    total = parallel.total(total)
    optimized *= replicas
    metrics = dict(
        zip(
            ("policy_loss", "value_loss", "entropy", "approx_kl"),
            (total / optimized).tolist(),
            strict=True,
        )
    )
    # approx_kl averages accepted minibatches only. A one-step update can
    # report zero there even when the following minibatch is far over target.
    return {
        **metrics,
        "kl_stop": kl_at_stop is not None,
        "kl_at_stop": kl_at_stop,
        "optimizer_samples": optimized,
    }
