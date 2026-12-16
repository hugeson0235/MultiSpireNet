from collections import Counter

import numpy as np
import pytest
from multispirenet import _native
from multispirenet.experiment import CHARACTERS, ENGINE
from multispirenet.model import Observation
from multispirenet.simulator import Games, reward


def test_real_engine_all_66_settings():
    assert ENGINE["game"] == "v0.115.0"
    assert ENGINE["revision"] == "afe80c52af115e71fb256d9357bad2a326ea2c2d"
    assert CHARACTERS == ("ironclad", "silent", "defect", "regent", "necrobinder", "fool")
    batch = _native.Batch(2)
    frames = batch.reset([(i, 100 + i, i // 11, i % 11, []) for i in range(66)])
    singletons = 0
    for _ in range(12):
        for i, frame in enumerate(frames):
            assert frame.outcome is None and frame.choices >= 1
            obs = Observation.decode(frame, i // 11, i % 11)
            assert len(obs.actions) == frame.choices == len(obs.kinds)
            assert len(np.unique(obs.actions)) == len(obs.actions)
            assert obs.actions.max() < len(obs.offsets)
            assert obs.ids.max() < _native.N_FEATURES
            assert np.isfinite(obs.weights).all()
        after = batch.step([(i, 0) for i in range(66)])
        singletons += sum(f.choices == 1 for f in frames)
        assert all(f.steps == g.steps + 1 for f, g in zip(after, frames, strict=True))
        frames = after
    assert singletons > 0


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
    assert reward(1, 3, "won") == 1.01
    assert reward(15, 15, None, 1) == 0
    assert reward(45, 46, "won") == 1.0
    assert reward(45, 46, "won", 1) == 1.0
    # At A10 the penultimate boss and the winning boss occupy two floors.
    assert reward(44, 46, "won", 2) == pytest.approx(1.10)
    assert reward(45, 46, "won", 1, encounter_rewards=False) == 1.01
    assert reward(15, 16, None, 1) == pytest.approx(0.10)
    assert reward(8, 9, None, elites_defeated=1) == pytest.approx(0.02)
    assert reward(0, 45, "won", 3, 5) == pytest.approx(1.67)
    assert reward(0, 46, "won", 4) == pytest.approx(1.72)
    assert all(reward(f, f + 1, None) == 0.01 for f in range(46))
    with pytest.raises(ValueError, match="more encounters"):
        reward(0, 1, None, 2)
    with pytest.raises(ValueError):
        reward(0, 1, "error")
    with pytest.raises(ValueError):
        reward(2, 0, None)
    with pytest.raises(ValueError):
        reward(1, 1, None, -1)
    with pytest.raises(ValueError):
        reward(1, 1, None, elites_defeated=-1)


@pytest.mark.parametrize("bonuses", [True, False])
def test_elite_defeat_across_reward_screen_and_restore(bonuses):
    # Defect seed 44, one action before defeating an elite on floor 8.
    games = Games(0, 1, encounter_rewards=bonuses)
    games._reset([(0, 44, 2, 0, [0] * 69)])
    stats = Counter()
    assert games.lanes[0].frame.elites == 0
    assert games.step([0], [0], stats) == ([0.0], [False])
    assert stats["elites"] == 1 and stats["floors"] == stats["bosses"] == 0
    saved = games.state()
    assert ("elites" in saved["lanes"][0]) == bonuses
    restored = Games(0, 1, encounter_rewards=bonuses)
    restored.restore(saved)
    for expected in (0, 0, 0, 0.02 if bonuses else 0.01):
        assert (
            games.step([0], [0], stats)
            == restored.step([0], [0], Counter())
            == (
                [expected],
                [False],
            )
        )
    assert stats["elites"] == stats["floors"] == 1
    if bonuses:
        saved["lanes"][0]["elites"] = 0
        with pytest.raises(ValueError, match="replay diverged"):
            restored.restore(saved)


def test_boss_bonus_paid_once_across_reward_screen_and_restore():
    # Defect seed 19 beats the first boss by always choosing the first action.
    games = Games(0, 1)
    games._reset([(0, 19, 2, 0, [])])
    stats = Counter()
    total = 0.0
    for _ in range(220):
        (value,), (ended,) = games.step([0], [0], stats)
        assert not ended
        total += value
        if stats["bosses"]:
            break
    frame = games.lanes[0].frame
    assert (frame.floor, frame.completed, frame.bosses) == (16, 15, 1)
    assert frame.cleared_bosses == 0
    assert value == 0
    assert stats["elites"] == 0
    assert total == pytest.approx(0.15)

    saved = games.state()
    restored = Games(0, 1)
    restored.restore(saved)
    # Take gold, open the card offer, pick a card and a relic, then move.
    for _ in range(5):
        rewards, ends = games.step([0], [0], stats)
        assert (rewards, ends) == restored.step([0], [0], Counter())
        total += rewards[0]
    assert games.lanes[0].frame.floor == 17
    assert stats["bosses"] == 1
    assert games.lanes[0].frame.cleared_bosses == 1
    assert total == pytest.approx(0.25)
    saved["lanes"][0]["bosses"] = 0
    with pytest.raises(ValueError, match="replay diverged"):
        restored.restore(saved)


def test_death_in_boss_room_pays_neither_boss_nor_floor():
    b = _native.Batch(1)
    f = b.reset([(0, 16, 4, 0, [])])[0]
    total = 0.0
    for _ in range(160):
        new = b.step([(0, 0)])[0]
        assert new.bosses == 0
        total += reward(f.completed, new.completed, new.outcome, new.bosses - f.bosses)
        f = new
        if f.outcome:
            break
    assert f.outcome == "lost" and f.floor == 16
    assert f.completed == 15
    assert total == pytest.approx(0.15)


def test_parallel_replay_and_floor_ledger():
    games = Games(4, 3)
    active = games.activate([(i, i % 6, i % 11) for i in range(24)])
    stats = Counter()
    rng = np.random.default_rng(71)
    for _ in range(58):
        choices = [int(rng.integers(len(r.actions))) for r in games.observe(active)]
        games.step(active, choices, stats)
    assert stats["episodes"] and stats["single_option_decisions"] and stats["floors"]
    lanes = games.lanes.values()
    assert stats["episode_floors"] + sum(lane.frame.completed for lane in lanes) == stats["floors"]
    assert stats["episode_decisions"] + sum(len(lane.history) for lane in lanes) == 58 * len(active)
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


# Actual Necrobinder trajectories, with one hexadecimal digit per legal action
# index. The final End Turn completes the tenth consecutive quiet round.
@pytest.mark.parametrize(
    "seed, floor, last_round, choices",
    [
        (
            613231462,
            3,
            13,
            (
                "2323103110122033103310330003200000b7444110311033101120332013103323031303"
                "33033303130324102330"
            ),
        ),
        (
            892073807,
            5,
            24,
            (
                "001131402110111012320111011310440111042202210322025110440211033101110220"
                "401013332320331301110311011102121011110111031101110111011101110121041101"
                "2101110111011104110121011104110"
            ),
        ),
    ],
)
def test_stalemate_replay_reset_and_reward(seed, floor, last_round, choices):
    history = [int(digit, 16) for digit in choices]
    games = Games(0, 1)
    games._reset([(0, seed, 4, 0, [])])
    stats = Counter()
    for choice in history[:-1]:
        _, done = games.step([0], [choice], stats)
        assert done == [False]
    saved = games.state()
    restored = Games(0, 2)
    restored.restore(saved)
    for group in [games, restored]:
        counts = Counter()
        reward_values, ends = group.step([0], history[-1:], counts)
        assert ends == [True] and reward_values == [0.0]
        assert counts["episodes"] == counts["stalemates"] == 1
        assert counts["wins"] == counts["bosses"] == counts["floors"] == 0
        assert counts["episode_decisions"] == len(history)
        assert counts["episode_floors"] == floor - 1
        lane = group.lanes[0]
        assert lane.seed != seed and lane.character == 4 and lane.level == 0
        assert lane.history == []
    assert restored.state() == games.state()

    # Even an old checkpoint with a much longer history stops at the same step.
    batch = _native.Batch(1)
    (frame,) = batch.reset([(0, seed, 4, 0, history + [999])])
    assert frame.outcome == "stalemate" and frame.choices == 0
    assert frame.steps == len(history) and frame.floor == floor
    assert frame.detail.endswith(f"through round {last_round}")
    assert frame.completed == floor - 1
