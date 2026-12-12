"""Greedy held-out games and paired specialist-minus-generalist comparisons."""

import json
import math
import statistics
import time
from collections import Counter
from dataclasses import asdict
from itertools import product
from pathlib import Path

import torch

from . import _native
from .experiment import CHARACTERS, ENGINE, POLICIES, Config
from .model import Observation, Policy, collate
from .simulator import Seeds
from .training import load_policy

FINISHED = ("won", "lost")


def summarize(rows: list[dict]) -> dict:
    counts = Counter(r["outcome"] for r in rows)
    done = [r for r in rows if r["outcome"] in FINISHED]
    return {
        "games": len(rows),
        "won": counts["won"],
        "lost": counts["lost"],
        "unfinished": counts["unfinished"] + counts["capped"],
        "errors": counts["error"],
        "win_rate": counts["won"] / len(done) if done else None,
        "mean_floors": statistics.mean(r["floors"] for r in done) if done else None,
        "mean_decisions": statistics.mean(r["decisions"] for r in done) if done else None,
    }


def summary(rows: list[dict], characters: tuple[int, ...]) -> dict:
    cells = {}
    for ch, level in product(characters, range(11)):
        key = f"{CHARACTERS[ch]}/A{level}"
        cells[key] = summarize([r for r in rows if (r["character"], r["level"]) == (ch, level)])
    rates = [cell["win_rate"] for cell in cells.values()]
    return {
        **summarize(rows),
        "macro_win_rate": statistics.mean(rates) if None not in rates else None,
        "by_level": {str(k): summarize([r for r in rows if r["level"] == k]) for k in range(11)},
        "by_cell": cells,
    }


def panel(seed: int, games: int) -> list[int]:
    if games < 1 or not 0 <= seed < 2**32:
        raise ValueError("invalid evaluation seed or games per cell")
    stream = Seeds(seed, evaluation=True)
    return [stream.next() for _ in range(games)]


@torch.inference_mode()
def play(
    model: Policy,
    device: torch.device,
    tasks: list[tuple[int, int, int]],
    batch_size: int,
    workers: int,
    limit: int | None,
) -> list[dict]:
    if batch_size <= 0 or (limit is not None and limit <= 0):
        raise ValueError("batch size and decision limit must be positive")
    batch = _native.Batch(workers)
    model.eval()
    pending = iter(tasks)
    games = {}
    frames = {}
    records = []

    def accept(i: int, frame: _native.Frame) -> None:
        info = games[i]
        outcome = frame.outcome
        if outcome is None and limit is not None and info["decisions"] >= limit:
            outcome = "unfinished"
        if outcome is None:
            frames[i] = frame
        else:
            records.append(
                {
                    **info,
                    "outcome": outcome,
                    "detail": frame.detail,
                    "floors": frame.completed,
                    "engine_steps": frame.steps,
                }
            )
            del games[i]

    available = list(range(min(len(tasks), batch_size)))
    while available or frames:
        starts = []
        for i in available:
            task = next(pending, None)
            if task is None:
                break
            ch, level, seed = task
            games[i] = {"character": ch, "level": level, "seed": seed, "decisions": 0}
            starts.append((i, seed, ch, level, []))
        available = []
        if starts:
            for start, f in zip(starts, batch.reset(starts), strict=True):
                accept(start[0], f)
                if start[0] not in games:
                    available.append(start[0])
        if frames:
            active = sorted(frames)
            obs = [
                Observation.decode(frames[i], games[i]["character"], games[i]["level"])
                for i in active
            ]
            logits, _ = model(collate(obs, device))
            choices = logits.argmax(-1).tolist()
            frames.clear()
            after = batch.step(list(zip(active, choices, strict=True)))
            for i, f in zip(active, after, strict=True):
                games[i]["decisions"] += 1
                accept(i, f)
                if i not in games:
                    available.append(i)
    return sorted(records, key=lambda r: (r["character"], r["level"], r["seed"]))


def evaluate(
    checkpoint: Path,
    device: torch.device,
    *,
    games: int,
    seed: int,
    batch_size: int,
    workers: int,
    limit: int | None = None,
) -> dict:
    model, config, decisions, schedule = load_policy(checkpoint, device)
    characters = tuple(sorted(set(config.characters)))
    tasks = list(product(characters, range(11), panel(seed, games)))
    start = time.perf_counter()
    rows = play(model, device, tasks, batch_size, workers, limit)
    elapsed = time.perf_counter() - start
    return {
        "config": asdict(config),
        "engine": ENGINE,
        "schedule_sha256": schedule,
        "trained_decisions": decisions,
        "selector": "greedy",
        "eval_seed": seed,
        "games_per_cell": games,
        "limit": limit,
        "batch_size": batch_size,
        "device": str(device),
        "seconds": elapsed,
        "decisions_per_second": sum(r["decisions"] for r in rows) / elapsed,
        "summary": summary(rows, characters),
        "runs": rows,
    }


def compare(paths: list[Path]) -> dict:
    """Match by seed within each cell. Unfinished pairs make the primary result incomplete."""
    indices = {}
    reference = None
    for path in paths:
        data = json.loads(path.read_text())
        cfg = Config(**data["config"])
        if cfg.policy in indices or data["trained_decisions"] != cfg.budget:
            raise ValueError("need one final checkpoint per policy")
        shared = {
            k: data[k]
            for k in (
                "engine",
                "schedule_sha256",
                "eval_seed",
                "games_per_cell",
                "selector",
                "limit",
            )
        }
        shared.update(size=cfg.size, training=cfg.common)
        if reference is not None and reference != shared:
            raise ValueError("different training or evaluation conditions")
        reference = shared
        seeds = panel(data["eval_seed"], data["games_per_cell"])
        rows = {(r["character"], r["level"], r["seed"]): r["outcome"] for r in data["runs"]}
        expected = set(product(set(cfg.characters), range(11), seeds))
        if set(rows) != expected or len(rows) != len(data["runs"]):
            raise ValueError("missing, duplicate or unmatched evaluation seeds")
        indices[cfg.policy] = rows
    if set(indices) != set(POLICIES):
        raise ValueError("need all six specialists and the generalist")
    pairs = []
    for (ch, level, seed), general in indices["generalist"].items():
        specialist = indices[CHARACTERS[ch]][ch, level, seed]
        diff = None
        if general in FINISHED and specialist in FINISHED:
            diff = int(specialist == "won") - int(general == "won")
        pairs.append(
            {
                "character": CHARACTERS[ch],
                "level": level,
                "seed": seed,
                "specialist": specialist,
                "generalist": general,
                "difference": diff,
            }
        )

    def mean(rows):
        return (
            statistics.mean(r["difference"] for r in rows)
            if all(r["difference"] is not None for r in rows)
            else None
        )

    a10 = [r for r in pairs if r["level"] == 10]
    primary = mean(a10)
    # The six characters share each held-out seed. Cluster by that seed for game uncertainty.
    se = None
    if primary is not None and len(seeds) > 1:
        by_seed = {seed: 0.0 for seed in seeds}
        for r in a10:
            by_seed[r["seed"]] += r["difference"] / 6
        se = statistics.stdev(by_seed.values()) / math.sqrt(len(seeds))
    return {
        "comparison": reference,
        "a10_difference": primary,
        "a10_eval_seed_se": se,
        "a10_by_character": {
            ch: mean([r for r in a10 if r["character"] == ch]) for ch in CHARACTERS
        },
        "macro_difference": mean(pairs),
        "by_level": {str(k): mean([r for r in pairs if r["level"] == k]) for k in range(11)},
        "incomplete_pairs": sum(p["difference"] is None for p in pairs),
        "pairs": pairs,
    }
