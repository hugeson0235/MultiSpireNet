"""Trainer state, atomic checkpoints and exact decision accounting."""

import json
import math
import os
import platform
import time
from contextlib import nullcontext
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch
from torch.nn.parallel import DistributedDataParallel

from . import parallel
from .experiment import ENGINE, LEGACY_REWARDS, Config, decisions_by_level, digest, plan
from .model import Policy
from .ppo import collect, optimize
from .simulator import Games

FORMAT = 1


def versions() -> dict:
    return {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "torch": str(torch.__version__),
        "cuda": torch.version.cuda,
    }


def load(path: Path) -> dict:
    data = torch.load(path, map_location="cpu", weights_only=True)
    if data["format"] != FORMAT or data["engine"] != ENGINE:
        raise ValueError("checkpoint format or engine does not match this build")
    return data


def load_policy(path: Path, device: torch.device) -> tuple[Policy, Config, int, str]:
    data = load(path)
    config = Config.from_settings(data["config"])
    policy = Policy(config.size)
    policy.load_state_dict(data["policy"])
    return (
        policy.eval().to(device),
        config,
        data["position"] * config.group_size,
        data["schedule_sha256"],
    )


class Trainer:
    def __init__(self, config: Config, levels: np.ndarray, device: torch.device, workers: int):
        self.replicas = parallel.size()
        if any(n % self.replicas for n in (config.total_groups, config.groups, config.minibatch)):
            raise ValueError(
                "total groups, groups per update and minibatch must divide evenly among workers"
            )
        self.config = config
        self.levels = levels
        self.device = device
        self.position = 0
        self.seconds = 0.0
        self.counts = np.zeros(11, dtype=np.int64)
        torch.manual_seed(config.seed)
        if config.bf16 and device.type == "cuda" and not torch.cuda.is_bf16_supported():
            raise ValueError("GPU does not support bfloat16")
        self.policy = Policy(config.size, bf16=config.bf16).to(device)
        self.learner = self.policy
        if self.replicas > 1:
            ids = [device.index] if device.type == "cuda" else None
            self.learner = DistributedDataParallel(
                self.policy, device_ids=ids, broadcast_buffers=False
            )
            torch.manual_seed(config.seed + (parallel.rank() + 1) * 1_000_003)
        self.optimizer = torch.optim.Adam(self.policy.parameters(), lr=config.lr)
        self.games = Games(config.seed, workers, encounter_rewards=config.encounter_rewards)

    @property
    def decisions(self) -> int:
        return self.position * self.config.group_size

    @property
    def update(self) -> int:
        return math.ceil(self.position / self.config.groups)

    def train_one(self) -> dict:
        config = self.config
        levels = self.levels[self.position : self.position + config.groups]
        if len(levels) == 0:
            raise ValueError("budget already exhausted")
        start = time.perf_counter()
        local_levels = levels[parallel.rank() :: self.replicas]
        rollout = collect(config, self.policy, self.games, local_levels, self.device)
        if self.replicas > 1:
            stats = parallel.total(torch.tensor(list(rollout.stats.values()), device=self.device))
            rollout.stats = dict(zip(rollout.stats, stats.tolist(), strict=True))
        collected = time.perf_counter()
        metrics = optimize(config, self.learner, self.optimizer, rollout)
        end = time.perf_counter()
        n = len(rollout.observations) * self.replicas
        if n != config.group_size * len(levels):
            raise RuntimeError("rollout did not fill the allocated groups")
        self.position += len(levels)
        self.counts += decisions_by_level(config, levels)
        self.seconds += end - start
        return {
            "update": self.update,
            "decisions": self.decisions,
            "budget": config.budget,
            "decisions_by_level": self.counts.tolist(),
            "rollout_decisions": n,
            "rollout_seconds": collected - start,
            "optimization_seconds": end - collected,
            "train_seconds": self.seconds,
            "decisions_per_second": n / (end - start),
            "mean_decisions_per_second": self.decisions / self.seconds,
            **rollout.stats,
            **metrics,
        }

    def save(self, path: Path) -> None:
        rank_states = parallel.gather_state(
            {
                "games": self.games.state(),
                "torch_rng": torch.get_rng_state(),
                "gpu_rng": torch.cuda.get_rng_state(self.device)
                if self.device.type == "cuda"
                else None,
            }
        )
        if parallel.rank() != 0:
            parallel.barrier()
            return
        tmp = path.with_suffix(".tmp")
        state = {
            "format": FORMAT,
            "config": self.config.settings,
            "engine": ENGINE,
            **self.config.reward_metadata,
            "versions": versions(),
            "device": self.device.type,
            "threads": torch.get_num_threads(),
            "policy": self.policy.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "schedule": torch.from_numpy(self.levels),
            "schedule_sha256": digest(self.levels),
            "position": self.position,
            "seconds": self.seconds,
            "ranks": rank_states,
        }
        torch.save(state, tmp)
        os.replace(tmp, path)
        parallel.barrier()

    def resume(self, path: Path) -> None:
        data = load(path)
        if any(data.get(k) != v for k, v in self.config.reward_metadata.items()):
            raise ValueError("resume requires the same reward rule and coefficients")
        if data["config"] != self.config.settings or data["schedule_sha256"] != digest(self.levels):
            raise ValueError("resume requires the same budget, policy and curriculum")
        if not np.array_equal(data["schedule"].numpy(), self.levels):
            raise ValueError("corrupt checkpoint schedule")
        if (data["device"], data["threads"], data["versions"]) != (
            self.device.type,
            torch.get_num_threads(),
            versions(),
        ):
            raise ValueError("resume requires the same runtime, device type and torch threads")
        self.position = data["position"]
        if not 0 <= self.position <= len(self.levels) or (
            self.position != len(self.levels) and self.position % self.config.groups
        ):
            raise ValueError("checkpoint is not at a rollout boundary")
        self.seconds = data["seconds"]
        self.counts[:] = decisions_by_level(self.config, self.levels[: self.position])
        self.policy.load_state_dict(data["policy"])
        self.optimizer.load_state_dict(data["optimizer"])
        if len(data["ranks"]) != self.replicas:
            raise ValueError("resume requires the same number of replicas")
        local = data["ranks"][parallel.rank()]
        self.games.restore(local["games"])
        torch.set_rng_state(local["torch_rng"])
        if self.device.type == "cuda":
            torch.cuda.set_rng_state(local["gpu_rng"], self.device)


def _repair_log(log: Path, update: int) -> None:
    """Discard only uncheckpointed updates after an interruption."""
    if not log.exists():
        return
    with log.open("r+b") as stream:
        for _ in range(update):
            if not stream.readline():
                return
        stream.truncate()


def train(
    config: Config,
    root: Path,
    device: torch.device,
    workers: int,
    *,
    resume: bool,
    save_every: int,
    max_updates: int | None,
    checkpoint_tokens: int | None = None,
) -> Path:
    if save_every <= 0 or (max_updates is not None and max_updates <= 0):
        raise ValueError("save-every and max-updates must be positive")
    if checkpoint_tokens is not None and checkpoint_tokens <= 0:
        raise ValueError("checkpoint-tokens must be positive")
    run = root / config.size / config.policy
    checkpoint = run / "latest.pt"
    log = run / "metrics.jsonl"
    if resume and not checkpoint.exists():
        raise FileNotFoundError(checkpoint)
    # Keep the previous objective when resuming a pre-bonus run. Both the
    # full manifest and the checkpoint must still match before collecting.
    manifest = root / "experiment.json"
    if resume and manifest.exists():
        saved = json.loads(manifest.read_text())
        if saved["rewards"] == LEGACY_REWARDS and "encounter_rewards" not in saved["config"]:
            config = replace(config, gamma=0.9999, encounter_rewards=False)
    if not resume and (checkpoint.exists() or (log.exists() and log.stat().st_size)):
        raise FileExistsError(f"{run} already exists, resume or use a new output directory")
    primary = parallel.rank() == 0
    if primary:
        levels = plan(config, root)
        run.mkdir(parents=True, exist_ok=True)
    parallel.barrier()
    if not primary:
        levels = plan(config, root)
    trainer = Trainer(config, levels, device, workers)
    trainer.policy.checkpoint_tokens = checkpoint_tokens
    if resume:
        trainer.resume(checkpoint)
        if primary:
            _repair_log(log, trainer.update)
    remaining = math.ceil((config.total_groups - trainer.position) / config.groups)
    steps = min(remaining, max_updates) if max_updates is not None else remaining
    with log.open("a", buffering=1) if primary else nullcontext() as stream:
        for i in range(steps):
            metrics = trainer.train_one()
            if primary:
                metrics["timestamp"] = time.time()
                line = json.dumps(metrics, allow_nan=False)
                print(line, file=stream)
                print(line, flush=True)
            if trainer.update == 1 or i + 1 == steps or trainer.update % save_every == 0:
                trainer.save(checkpoint)
    return checkpoint
