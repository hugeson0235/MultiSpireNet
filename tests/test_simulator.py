from collections import Counter

import numpy as np
import pytest
from sts2net import _native
from sts2net.experiment import CHARACTERS, ENGINE
from sts2net.model import Observation
from sts2net.simulator import Games, reward


def test_real_engine_all_66_settings():
    assert ENGINE["game"] == "v0.114.0"
    assert ENGINE["revision"] == "bdaa111ffd9ef42c33a8837c19222776d7e8f9e2"
    assert CHARACTERS == ("ironclad", "silent", "defect", "regent", "necrobinder", "fool")
    batch = _native.Batch(2)
    frames = batch.reset([(i, 100 + i, i // 11, i % 11, []) for i in range(66)])
    forced = 0
    for _ in range(12):
        for i, frame in enumerate(frames):
            assert frame.outcome is None and frame.choices >= 2
            obs = Observation.decode(frame, i // 11, i % 11)
            assert len(obs.actions) == frame.choices == len(obs.kinds)
            assert len(np.unique(obs.actions)) == len(obs.actions)
            assert obs.actions.max() < len(obs.offsets)
            assert obs.ids.max() < _native.N_FEATURES
            assert np.isfinite(obs.weights).all()
        after = batch.step([(i, 0) for i in range(66)])
        forced += sum(f.steps - g.steps - 1 for f, g in zip(after, frames, strict=True))
        frames = after
    assert forced > 0


def test_checked_before_mutation_and_ordered():
    batch = _native.Batch(2)
    specs = [(9, 123, 5, 10, []), (2, 678, 2, 5, [])]
    start = batch.reset(specs)
    with pytest.raises(ValueError):
        batch.step([(9, 0), (2, start[1].choices)])
    with pytest.raises(ValueError):
        batch.step([(9, 0), (9, 0)])
    with pytest.raises(ValueError):
        batch.reset([(7, 999, 2, 11, [])])
    valid = batch.step([(2, 0), (9, 0)])
    restored = batch.reset([(9, 123, 5, 10, [0]), (2, 678, 2, 5, [0])])
    assert [f.data for f in valid] == [f.data for f in reversed(restored)]


def test_turning_rooms_into_rewards_once():
    assert reward(1, 1, None) == 0
    assert reward(1, 2, None) == 0.01
    assert reward(1, 1, "lost") == 0
    assert reward(1, 3, "won") == 1.02
    with pytest.raises(ValueError):
        reward(0, 1, "error")
    with pytest.raises(ValueError):
        reward(2, 0, None)


def test_death_does_not_pay_for_entering_last_room():
    b = _native.Batch(1)
    f = b.reset([(0, 50, 0, 0, [])])[0]
    total = 0.0
    entered = False
    for step in range(500):
        new = b.step([(0, step % f.choices)])[0]
        total += reward(f.completed, new.completed, new.outcome)
        if new.floor > f.floor and new.completed < new.floor:
            entered = True
        f = new
        if f.outcome:
            break
    assert f.outcome == "lost" and entered
    assert f.completed == f.floor - 1
    assert total == pytest.approx(f.completed * 0.01)


def test_parallel_replay_and_floor_ledger():
    games = Games(4, 3)
    active = games.activate([(i, i % 6, i % 11) for i in range(24)])
    stats = Counter()
    rng = np.random.default_rng(71)
    for _ in range(58):
        choices = [int(rng.integers(len(r.actions))) for r in games.observe(active)]
        games.step(active, choices, stats)
    assert stats["episodes"] and stats["forced"] and stats["floors"]
    state = games.state()
    restored = Games(4, 1)
    restored.restore(state)
    assert restored.state() == state
    for _ in range(6):
        choices = [len(r.actions) - 1 for r in games.observe(active)]
        assert games.step(active, choices, Counter()) == restored.step(active, choices, Counter())
        assert games.state() == restored.state()
    state["lanes"][0]["paid"] += 1
    with pytest.raises(ValueError, match="replay diverged"):
        restored.restore(state)
