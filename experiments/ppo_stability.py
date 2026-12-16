"""Compare PPO updates from a single-GPU Large checkpoint. Never save training state.

The paired run uses a fresh control rollout at each update. A single arm
instead collects subsequent rollouts under its own updated policy.
"""

import argparse
import copy
import json
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch
from multispirenet.experiment import Config, curriculum
from multispirenet.model import collate
from multispirenet.ppo import collect, optimize
from multispirenet.training import Trainer, load
from torch.distributions import Categorical, kl_divergence

# Learning rate, minibatch size, entropy coefficient. The first three
# comparisons change one parameter at a time on the way to the proposal.
ARMS = {
    "baseline": (1e-4, 256, 0.002),
    "lr_only": (3e-5, 256, 0.002),
    "larger_batch": (3e-5, 512, 0.002),
    "proposed": (3e-5, 512, 0.005),
    "1e-5": (1e-5, 512, 0.005),
    "3e-6": (3e-6, 512, 0.005),
    "1e-6": (1e-6, 512, 0.005),
    "3e-6_base_entropy": (3e-6, 512, 0.002),
    "3e-6_small_batch": (3e-6, 256, 0.005),
    "1e-6_base_entropy": (1e-6, 512, 0.002),
    "1e-6_lr_only": (1e-6, 256, 0.002),
    "3e-7": (3e-7, 512, 0.005),
}
DEFAULT_ARMS = tuple(ARMS)[1:11]


def sync():
    torch.cuda.synchronize()
    return time.perf_counter()


@torch.no_grad()
def predict(policy, batches):
    policy.eval()
    distributions, values = [], []
    for x in batches:
        logits, val = policy(x)
        distributions.append(Categorical(logits=logits, validate_args=False))
        values.append(val)
    entropy = torch.cat([d.entropy() for d in distributions]).mean()
    return distributions, entropy.item(), torch.cat(values)


@torch.no_grad()
def changes(before, after, actions, clip):
    """Exact categorical KL per probed state and clip fraction for sampled actions."""
    kl, ratios, free = [], [], []
    sizes = [len(d.logits) for d in before]
    for old, new, a in zip(before, after, actions.split(sizes), strict=True):
        kl.append(kl_divergence(old, new))
        ratios.append((new.log_prob(a) - old.log_prob(a)).exp())
        free.append(old.logits.isfinite().sum(dim=1) > 1)
    kl, ratio, free = torch.cat(kl), torch.cat(ratios), torch.cat(free)
    # A few near-deterministic states can dominate the rollout mean.
    largest = kl.topk(max(1, round(len(kl) * 0.01))).values
    return {
        "post_kl": kl.mean().item(),
        "top_one_percent_kl_share": (largest.sum() / kl.sum().clamp_min(1e-12)).item(),
        "peak_state_kl": kl.max().item(),
        "post_kl_nonforced": kl[free].mean().item() if free.any() else None,
        "post_clip_fraction": ((ratio - 1).abs() > clip).float().mean().item(),
    }


def reward_cycles(rollout, horizon):
    """Count returns to an identical card reward screen after opening or closing it.

    Only repeat decisions inside a rollout count. Ignore the initial pair and
    any repetition across the rollout boundary. IDs are from sts2_e2e::contracts::ak.
    """
    rows = rollout.observations
    take, skip = 45, 18
    kinds = np.array([row.kinds[a] for row, a in zip(rows, rollout.actions.tolist(), strict=True)])
    kinds = kinds.reshape(horizon, -1)
    opening, closing = kinds == take, kinds == skip
    repeats = (opening[2:] & closing[1:-1] & opening[:-2]) | (
        closing[2:] & opening[1:-1] & closing[:-2]
    )
    width = kinds.shape[1]
    for t, lane in zip(*np.nonzero(repeats), strict=True):
        a, b = rows[t * width + lane], rows[(t + 2) * width + lane]
        # Observation.decode stores views of a single immutable frame buffer.
        if a.kinds.base != b.kinds.base:
            repeats[t, lane] = False
    return {
        "repeated_reward_decisions": int(repeats.sum()),
        "full_reward_cycle_lanes": int(repeats.all(axis=0).sum()),
    }


def run(args):
    device = torch.device("cuda")
    d = load(args.checkpoint)
    torch.set_num_threads(d["threads"])
    base = Config.from_settings(d["config"])
    if base != Config(bf16=True, gamma=0.9999, encounter_rewards=False) or ARMS["baseline"] != (
        base.lr,
        base.minibatch,
        base.entropy_coef,
    ):
        raise ValueError("expected the original Large BF16 generalist configuration")
    del d
    tr = Trainer(base, curriculum(base), device, 8)
    tr.resume(args.checkpoint)
    if args.updates < 1 or tr.position + args.updates * base.groups > base.total_groups:
        raise ValueError("need enough complete updates left in this checkpoint")
    with args.out.open("x", buffering=1) as log:
        for index in range(args.updates):
            offset = tr.position
            t = sync()
            rollout = collect(
                base, tr.policy, tr.games, tr.levels[offset : offset + base.groups], device
            )
            rollout_time = sync() - t
            n = len(rollout.observations)
            cycles = reward_cycles(rollout, base.horizon)
            cpu_rng = torch.get_rng_state()
            gpu_rng = torch.cuda.get_rng_state()
            # A separate generator keeps the diagnostic sample independent of
            # both the curriculum draw and the minibatch shuffles.
            sample = np.arange(n)
            if not args.full:
                sample = np.random.default_rng([793, index]).choice(n, n // 8, replace=False)
            batches = [
                collate([rollout.observations[j] for j in ids], device)
                for ids in np.array_split(sample, len(sample) // 192)
            ]
            references, ent0, v0 = predict(tr.policy, batches)
            idx = torch.as_tensor(sample, device=device)
            ret = rollout.returns[idx]
            if args.mode == "paired":
                # Restore Adam moments and step counters as well as the weights.
                # Rotate trial order and always carry the baseline forward last.
                actor = copy.deepcopy(tr.policy.state_dict())
                adam = copy.deepcopy(tr.optimizer.state_dict())
                start = index % len(args.arms)
                order = [*args.arms[start:], *args.arms[:start], "baseline"]
            else:
                order = [args.mode]
            for name in order:
                lr, mb, ent = ARMS[name]
                cfg = replace(base, lr=lr, minibatch=mb, entropy_coef=ent)
                if args.mode == "paired":
                    tr.policy.load_state_dict(actor)
                    tr.policy.zero_grad(set_to_none=True)
                    tr.optimizer.load_state_dict(copy.deepcopy(adam))
                for group in tr.optimizer.param_groups:
                    group["lr"] = lr
                torch.set_rng_state(cpu_rng)
                torch.cuda.set_rng_state(gpu_rng)
                torch.cuda.reset_peak_memory_stats()
                start_time = sync()
                stats = optimize(cfg, tr.policy, tr.optimizer, rollout)
                elapsed = sync() - start_time
                peak = torch.cuda.max_memory_allocated()
                after, ent1, v1 = predict(tr.policy, batches)
                result = dict(
                    arm=name,
                    mode=args.mode,
                    update=tr.update + 1,
                    lr=lr,
                    minibatch=mb,
                    entropy_coef=ent,
                    n=n,
                    kl_target=cfg.target_kl,
                    probe_n=len(sample),
                    entropy_before=ent0,
                    entropy_after=ent1,
                    value_mse_before=(v0 - ret).square().mean().item(),
                    value_mse_after=(v1 - ret).square().mean().item(),
                    optimizer_steps=stats["optimizer_samples"] // mb,
                    rollout_passes=stats["optimizer_samples"] / n,
                    rollout_seconds=rollout_time,
                    optimization_seconds=elapsed,
                    decisions_s=n / (rollout_time + elapsed),
                    peak_bytes=peak,
                    **changes(references, after, rollout.actions[idx], cfg.clip),
                    **cycles,
                    **rollout.stats,
                    **stats,
                )
                print(json.dumps(result, allow_nan=False), file=log)
                print(
                    f"{tr.update + 1} {name} steps={result['optimizer_steps']} "
                    f"KL={result['post_kl']:.5f} optimize={elapsed:.2f}s",
                    flush=True,
                )
            tr.position += base.groups
            if args.mode == "paired":
                del actor, adam
            del rollout, batches, references, after


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("out", type=Path, help="new JSON Lines file")
    p.add_argument("--mode", choices=["paired", *ARMS], default="paired")
    p.add_argument(
        "--arms",
        nargs="+",
        choices=tuple(ARMS)[1:],
        default=DEFAULT_ARMS,
        help="paired alternatives, baseline is always included",
    )
    p.add_argument("--updates", type=int, default=5)
    p.add_argument(
        "--full", action="store_true", help="probe all states instead of a random eighth"
    )
    run(p.parse_args())
