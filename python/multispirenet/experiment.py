"""Fixed comparison contract and deterministic degree-10 Bernstein curriculum."""

import hashlib
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from . import _native
from .model import SIZES

CHARACTERS = tuple(_native.CHARACTERS)
POLICIES = (*CHARACTERS, "generalist")
DEFAULT_BUDGET = 999_997_440
REWARDS = {"floor": 0.01, "elite": 0.02, "boss": 0.1, "win": 1.0}
LEGACY_REWARDS = {"floor": 0.01, "win": 1.0}
ENGINE = {
    "game": _native.GAME_VERSION,
    "revision": _native.ENGINE_REV,
    "core": _native.CORE_HASH,
    "e2e": _native.E2E_HASH,
    "schema": _native.SCHEMA,
    "stalemate_rounds": _native.STALEMATE_ROUNDS,
}


@dataclass(frozen=True)
class Config:
    size: str = "large"
    policy: str = "generalist"
    seed: int = 0
    budget: int = DEFAULT_BUDGET
    horizon: int = 128
    groups: int = 32
    minibatch: int = 256
    bf16: bool = False
    gamma: float = 1.0
    gae_lambda: float = 0.99
    clip: float = 0.2
    lr: float = 1e-4
    epochs: int = 3
    value_coef: float = 0.5
    entropy_coef: float = 0.002
    max_norm: float = 1.0
    target_kl: float = 0.012
    encounter_rewards: bool = True

    def __post_init__(self):
        if self.size not in SIZES or self.policy not in POLICIES:
            raise ValueError("unknown model size or policy")
        if not 0 <= self.seed < 2**32:
            raise ValueError("seed must be an unsigned 32-bit integer")
        if not math.isfinite(self.lr) or self.lr < 0:
            raise ValueError("learning rate must be finite and nonnegative")
        if not math.isfinite(self.entropy_coef) or self.entropy_coef < 0:
            raise ValueError("entropy coefficient must be finite and nonnegative")
        if min(self.horizon, self.groups, self.minibatch, self.epochs) < 1:
            raise ValueError("batch dimensions and epochs must be positive")
        if self.budget % self.group_size or self.total_groups < 2:
            raise ValueError(f"budget must be at least two complete groups of {self.group_size}")

    @property
    def group_size(self) -> int:
        return 6 * self.horizon

    @property
    def total_groups(self) -> int:
        return self.budget // self.group_size

    @property
    def characters(self) -> tuple[int, ...]:
        if self.policy == "generalist":
            return tuple(range(6))
        return (CHARACTERS.index(self.policy),) * 6

    @classmethod
    def from_settings(cls, settings: dict) -> "Config":
        # Checkpoints predating encounter bonuses have no flag.
        return cls(**({"encounter_rewards": False} | settings))

    @property
    def settings(self) -> dict:
        settings = asdict(self)
        if not self.encounter_rewards:
            del settings["encounter_rewards"]
        return settings

    @property
    def rewards(self) -> dict:
        return REWARDS if self.encounter_rewards else LEGACY_REWARDS

    @property
    def reward_metadata(self) -> dict:
        metadata = {"rewards": self.rewards}
        if self.encounter_rewards:
            metadata["reward_rule"] = "highest_per_floor"
        return metadata

    @property
    def common(self) -> dict:
        return {k: v for k, v in self.settings.items() if k not in ("size", "policy")}


def curriculum(config: Config) -> np.ndarray:
    # A separate RNG ensures model initialization or episode lengths cannot affect the draw.
    rng = np.random.default_rng([config.seed, 0xB10])
    p = np.linspace(0, 1, config.total_groups)
    return rng.binomial(10, p).astype(np.uint8)


def digest(levels: np.ndarray) -> str:
    return hashlib.sha256(levels.tobytes()).hexdigest()


def decisions_by_level(config: Config, levels: np.ndarray) -> list[int]:
    return (np.bincount(levels, minlength=11) * config.group_size).tolist()


def plan(config: Config, root: Path) -> np.ndarray:
    """All 21 runs in a comparison share this directory, schedule and training seed."""
    levels = curriculum(config)
    metadata = {
        "engine": ENGINE,
        **config.reward_metadata,
        "config": config.common,
        "schedule_sha256": digest(levels),
        "decisions_by_level": decisions_by_level(config, levels),
        "decisions_per_policy": config.budget,
        "generalist_decisions_per_character": config.budget // 6,
        "updates_per_policy": math.ceil(config.total_groups / config.groups),
        "full_matrix_decisions": len(SIZES) * len(POLICIES) * config.budget,
        "policies": list(POLICIES),
        "sizes": list(SIZES),
    }
    root.mkdir(exist_ok=True, parents=True)
    manifest = root / "experiment.json"
    schedule = root / "levels.npy"
    if manifest.exists():
        if json.loads(manifest.read_text()) != metadata:
            raise ValueError("experiment settings changed, use a new output directory")
        saved = np.load(schedule, allow_pickle=False)
        if saved.dtype != levels.dtype or not np.array_equal(saved, levels):
            raise ValueError("saved curriculum does not match experiment")
        return saved
    np.save(schedule, levels, allow_pickle=False)
    manifest.write_text(json.dumps(metadata, indent=2) + "\n")
    return levels


def slots(config: Config, levels: np.ndarray) -> list[tuple[int, int, int]]:
    """Stable lane per (level, concurrent group at that level, seat)."""
    occurrences = [0] * 11
    result = []
    for value in levels:
        level = int(value)
        base = 6 * (11 * occurrences[level] + level)
        occurrences[level] += 1
        result.extend((base + seat, ch, level) for seat, ch in enumerate(config.characters))
    return result
