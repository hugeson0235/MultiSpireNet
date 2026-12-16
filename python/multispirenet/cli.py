"""Command line for planning, measuring, training and evaluating MultiSpireNet."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from . import parallel
from .budget import project
from .evaluation import compare, evaluate
from .experiment import DEFAULT_BUDGET, ENGINE, POLICIES, Config, plan
from .model import SIZES
from .training import Trainer, train, versions


def _runtime(parser):
    parser.add_argument("--device", default="cpu", help="cpu, cuda or cuda:N")
    parser.add_argument("--workers", type=int, default=2, help="Rust simulation threads")
    parser.add_argument("--threads", type=int, default=2, help="Torch CPU threads")


def _experiment(parser):
    parser.add_argument("--seed", type=int, default=0, help="training seed")
    parser.add_argument("--budget", type=int, default=DEFAULT_BUDGET)
    parser.add_argument("--horizon", type=int, default=128)
    parser.add_argument("--groups", type=int, default=32, help="six simultaneous lanes per group")
    parser.add_argument("--minibatch", type=int, default=256)
    parser.add_argument("--lr", type=float, default=Config.lr, help="Adam learning rate")
    parser.add_argument("--entropy-coef", type=float, default=Config.entropy_coef)
    parser.add_argument("--bf16", action="store_true", help="enable bfloat16 autocast")


def _model(parser):
    parser.add_argument("--size", choices=SIZES, default="large")
    parser.add_argument("--policy", choices=POLICIES, default="generalist")


def parser() -> argparse.ArgumentParser:
    root = argparse.ArgumentParser(prog="multispirenet")
    commands = root.add_subparsers(dest="command", required=True)
    commands.add_parser("info", help="print simulator and runtime versions")

    p = commands.add_parser("plan", help="create or verify one shared experiment schedule")
    p.add_argument("--root", type=Path, required=True)
    _experiment(p)

    p = commands.add_parser("train", help="train a single policy, optionally in stages")
    p.add_argument("--root", type=Path, required=True)
    _experiment(p)
    _model(p)
    _runtime(p)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--max-updates", type=int, help="stop early without rescaling the curriculum")
    p.add_argument("--save-every", type=int, default=50)
    p.add_argument(
        "--checkpoint-tokens",
        type=int,
        help="recompute block activations at or above this many padded tokens per local minibatch",
    )

    p = commands.add_parser("bench", help="run isolated PPO updates without writing checkpoints")
    _model(p)
    _runtime(p)
    p.add_argument("--horizon", type=int, default=32)
    p.add_argument("--groups", type=int, default=4)
    p.add_argument("--minibatch", type=int, default=64)
    p.add_argument("--bf16", action="store_true", help="enable bfloat16 autocast")
    p.add_argument("--warmup", type=int, default=1)
    p.add_argument("--updates", type=int, default=3)

    p = commands.add_parser("eval", help="greedy evaluation on all supported character-level cells")
    _runtime(p)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("--games", type=int, required=True, help="held-out seeds per cell")
    p.add_argument("--seed", type=int, default=0, help="evaluation panel seed")
    p.add_argument("--batch-size", type=int, default=48)
    p.add_argument("--out", type=Path, required=True)

    p = commands.add_parser("compare", help="paired differences for one size and training seed")
    p.add_argument("files", type=Path, nargs=7)
    p.add_argument("--out", type=Path, required=True)

    p = commands.add_parser("estimate", help="project wall time from measured decisions/s")
    p.add_argument(
        "--rates",
        type=float,
        nargs="+",
        required=True,
        help="Small Medium Large, or one aggregate rate with --single",
    )
    p.add_argument("--devices", type=int, required=True)
    p.add_argument("--budget", type=int, default=DEFAULT_BUDGET)
    p.add_argument("--single", action="store_true", help="aggregate throughput for one policy")
    return root


def benchmark(args, device: torch.device) -> dict:
    if args.warmup < 0 or args.updates < 1:
        raise ValueError("invalid warmup or update count")
    groups = args.groups * (args.warmup + args.updates)
    config = Config(
        size=args.size,
        policy=args.policy,
        budget=max(groups, 2) * 6 * args.horizon,
        horizon=args.horizon,
        groups=args.groups,
        minibatch=args.minibatch,
        bf16=args.bf16,
    )
    # Exercise multiple difficulties in a throwaway benchmark. Never write a training schedule.
    levels = np.rint(np.linspace(0, 10, config.total_groups)).astype(np.uint8)
    trainer = Trainer(config, levels, device, args.workers)
    for _ in range(args.warmup):
        trainer.train_one()
    metrics = [trainer.train_one() for _ in range(args.updates)]
    decisions = sum(m["rollout_decisions"] for m in metrics)
    rollout = sum(m["rollout_seconds"] for m in metrics)
    learning = sum(m["optimization_seconds"] for m in metrics)
    return {
        "size": args.size,
        "policy": args.policy,
        "device": str(device),
        "accelerator": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "replicas": parallel.size(),
        "bf16": args.bf16,
        "parameters": sum(p.numel() for p in trainer.policy.parameters()),
        "workers": args.workers,
        "threads": args.threads,
        "groups": args.groups,
        "horizon": args.horizon,
        "minibatch": args.minibatch,
        "warmup_updates": args.warmup,
        "updates": args.updates,
        "decisions": decisions,
        "single_option_decisions": sum(m["single_option_decisions"] for m in metrics),
        "episodes": sum(m["episodes"] for m in metrics),
        "stalemates": sum(m["stalemates"] for m in metrics),
        "optimizer_samples": sum(m["optimizer_samples"] for m in metrics),
        "rollout_seconds": rollout,
        "optimization_seconds": learning,
        "rollout_decisions_per_second": decisions / rollout,
        "decisions_per_second": decisions / (rollout + learning),
    }


def _run(args) -> dict:
    if args.command == "info":
        return {
            "engine": ENGINE,
            "versions": versions(),
            "cuda_available": torch.cuda.is_available(),
        }
    if args.command == "estimate":
        return project(args.rates, args.devices, args.budget, single=args.single)
    if args.command in ("train", "plan"):
        config = Config(
            policy=getattr(args, "policy", "generalist"),
            size=getattr(args, "size", "large"),
            seed=args.seed,
            budget=args.budget,
            horizon=args.horizon,
            groups=args.groups,
            minibatch=args.minibatch,
            lr=args.lr,
            entropy_coef=args.entropy_coef,
            bf16=args.bf16,
        )
        if args.command == "plan":
            plan(config, args.root)
            return json.loads((args.root / "experiment.json").read_text())
    if args.command != "compare":
        device = torch.device(args.device)
        if device.type not in ("cpu", "cuda") or (
            device.type == "cuda" and not torch.cuda.is_available()
        ):
            raise ValueError(f"device unavailable: {device}")
        if args.threads <= 0:
            raise ValueError("threads must be positive")
        torch.set_num_threads(args.threads)
        if args.command in ("bench", "train"):
            device = parallel.initialize(device)
    if args.command == "train":
        path = train(
            config,
            args.root,
            device,
            args.workers,
            resume=args.resume,
            save_every=args.save_every,
            max_updates=args.max_updates,
            checkpoint_tokens=args.checkpoint_tokens,
        )
        return {"checkpoint": str(path)}
    if args.command == "bench":
        return benchmark(args, device)
    if args.out.exists():
        raise FileExistsError(args.out)
    if args.command == "eval":
        result = evaluate(
            args.checkpoint,
            device,
            games=args.games,
            seed=args.seed,
            batch_size=args.batch_size,
            workers=args.workers,
        )
    else:
        result = compare(args.files)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    if args.command == "eval":
        summary = result["summary"]
        return {
            "games": summary["games"],
            "errors": summary["errors"],
            "unfinished": summary["unfinished"],
            "macro_win_rate": summary["macro_win_rate"],
            "a10": summary["by_level"]["10"],
            "decisions_per_second": result["decisions_per_second"],
            "out": str(args.out),
        }
    return {k: v for k, v in result.items() if k != "pairs"} | {"out": str(args.out)}


def main():
    p = parser()
    args = p.parse_args()
    try:
        result = _run(args)
        if parallel.rank() == 0:
            print(json.dumps(result, indent=2, allow_nan=False))
    except (ValueError, OSError, RuntimeError) as exc:
        p.error(str(exc))
    finally:
        parallel.close()
