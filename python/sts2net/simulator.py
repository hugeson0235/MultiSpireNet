"""Keep games alive between chunks and replay each chosen action when restoring."""

import hashlib
from dataclasses import dataclass

import numpy as np

from . import _native, parallel
from .experiment import LEGACY_REWARDS, REWARDS
from .model import Observation

SEED_SPACE = 1 << 30


class Seeds:
    """Permute each half of the engine's 31-bit seed space without repetition."""

    def __init__(self, seed: int, *, evaluation: bool = False):
        rng = np.random.default_rng([seed, 0x5EED])
        self.multiplier = 2 * int(rng.integers(SEED_SPACE // 2)) + 1
        self.offset = int(rng.integers(SEED_SPACE))
        self.base = SEED_SPACE if evaluation else 0
        self.position = 0 if evaluation else parallel.rank()
        self.stride = 1 if evaluation else parallel.size()

    def next(self) -> int:
        if self.position >= SEED_SPACE:
            raise RuntimeError("game seed stream exhausted")
        number = (self.position * self.multiplier + self.offset) % SEED_SPACE
        self.position += self.stride
        return self.base + number


def reward(
    previous: int,
    completed: int,
    outcome: str | None,
    bosses_defeated: int = 0,
    elites_defeated: int = 0,
    *,
    encounter_rewards: bool = True,
) -> float:
    """Credit one chosen action before resetting any finished game."""
    if (
        completed < previous
        or bosses_defeated < 0
        or elites_defeated < 0
        or outcome not in (None, "lost", "won", "stalemate")
    ):
        raise ValueError("invalid game transition")
    floors = completed - previous
    won = outcome == "won"
    if not encounter_rewards:
        return LEGACY_REWARDS["floor"] * floors + LEGACY_REWARDS["win"] * won

    # Only resolved floors enter the reward ledger. A victory replaces the
    # final boss payment, even if that combat ended several decisions ago.
    if not floors:
        return REWARDS["win"] if won else 0.0
    if bosses_defeated + elites_defeated > floors:
        raise ValueError("more encounters than cleared floors")
    if won:
        floors -= 1
        if bosses_defeated:
            bosses_defeated -= 1
        elif elites_defeated:
            elites_defeated -= 1
    regular = floors - elites_defeated - bosses_defeated
    return (
        REWARDS["floor"] * regular
        + REWARDS["elite"] * elites_defeated
        + REWARDS["boss"] * bosses_defeated
        + REWARDS["win"] * won
    )


def check(frame: _native.Frame, seed: int) -> None:
    if frame.outcome not in (None, "won", "lost", "stalemate"):
        raise RuntimeError(f"simulator {frame.outcome}, seed={seed}: {frame.detail}")


@dataclass(slots=True)
class Lane:
    seed: int
    character: int
    level: int
    history: list[int]
    frame: _native.Frame
    view: Observation

    def record(self, *, encounter_rewards: bool = True) -> dict:
        record = {
            "seed": self.seed,
            "character": self.character,
            "level": self.level,
            "history": self.history.copy(),
            "paid": self.frame.completed,
            "bosses": self.frame.bosses,
            "steps": self.frame.steps,
            "floor": self.frame.floor,
            "choices": self.frame.choices,
            "observation": hashlib.sha256(self.frame.data).hexdigest(),
        }
        if encounter_rewards:
            record["elites"] = self.frame.elites
            record["cleared_elites"] = self.frame.cleared_elites
            record["cleared_bosses"] = self.frame.cleared_bosses
        return record


class Games:
    def __init__(self, seed: int, workers: int, *, encounter_rewards: bool = True):
        self.batch = _native.Batch(workers)
        self.seeds = Seeds(seed)
        self.encounter_rewards = encounter_rewards
        self.lanes: dict[int, Lane] = {}

    def _reset(self, starts: list[tuple[int, int, int, int, list[int]]]) -> None:
        if not starts:
            return
        for (slot, seed, ch, level, history), frame in zip(
            starts, self.batch.reset(starts), strict=True
        ):
            check(frame, seed)
            if frame.outcome is not None:
                raise RuntimeError(f"no decision at reset for seed {seed}")
            self.lanes[slot] = Lane(
                seed, ch, level, history, frame, Observation.decode(frame, ch, level)
            )

    def activate(self, assignments: list[tuple[int, int, int]]) -> list[int]:
        starts = []
        for slot, ch, level in assignments:
            lane = self.lanes.get(slot)
            if lane is None:
                starts.append((slot, self.seeds.next(), ch, level, []))
            elif (lane.character, lane.level) != (ch, level):
                raise ValueError("cannot change the character or level of an unfinished game")
        self._reset(starts)
        return [slot for slot, _, _ in assignments]

    def observe(self, active: list[int]) -> list[Observation]:
        return [self.lanes[i].view for i in active]

    def step(
        self, active: list[int], choices: list[int], stats: dict
    ) -> tuple[list[float], list[bool]]:
        frames = self.batch.step(list(zip(active, choices, strict=True)))
        rewards, ends, starts = [], [], []
        for i, choice, frame in zip(active, choices, frames, strict=True):
            lane = self.lanes[i]
            check(frame, lane.seed)
            elites = frame.elites - lane.frame.elites
            bosses = frame.bosses - lane.frame.bosses
            rewards.append(
                reward(
                    lane.frame.completed,
                    frame.completed,
                    frame.outcome,
                    bosses_defeated=frame.cleared_bosses - lane.frame.cleared_bosses,
                    elites_defeated=frame.cleared_elites - lane.frame.cleared_elites,
                    encounter_rewards=self.encounter_rewards,
                )
            )
            ends.append(frame.outcome is not None)
            stats["floors"] += frame.completed - lane.frame.completed
            stats["elites"] += elites
            stats["bosses"] += bosses
            stats["single_option_decisions"] += int(lane.frame.choices == 1)
            if frame.outcome is None:
                lane.history.append(choice)
                lane.frame = frame
                lane.view = Observation.decode(frame, lane.character, lane.level)
            else:
                stats["episodes"] += 1
                # Include the entire finished game, even across rollout boundaries.
                stats["episode_floors"] += frame.completed
                stats["episode_decisions"] += len(lane.history) + 1
                stats["wins"] += int(frame.outcome == "won")
                if frame.outcome == "stalemate":
                    stats["stalemates"] += 1
                starts.append((i, self.seeds.next(), lane.character, lane.level, []))
        self._reset(starts)
        return rewards, ends

    def state(self) -> dict:
        return {
            "position": self.seeds.position,
            "lanes": {
                i: lane.record(encounter_rewards=self.encounter_rewards)
                for i, lane in self.lanes.items()
            },
        }

    def restore(self, state: dict) -> None:
        self.seeds.position = state["position"]
        self.lanes.clear()
        self._reset(
            [
                (i, x["seed"], x["character"], x["level"], x["history"].copy())
                for i, x in state["lanes"].items()
            ]
        )
        if self.state() != state:
            raise ValueError("simulator replay diverged from checkpoint")
