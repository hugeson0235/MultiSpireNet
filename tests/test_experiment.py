import functools
import operator
from dataclasses import replace

import numpy as np
import pytest
from multispirenet.budget import project
from multispirenet.experiment import (
    CHARACTERS,
    DEFAULT_BUDGET,
    POLICIES,
    Config,
    curriculum,
    decisions_by_level,
    plan,
    slots,
)
from multispirenet.simulator import SEED_SPACE, Seeds


def test_fresh_training_objective():
    config = Config()
    assert config.gamma == 1.0 and config.gae_lambda == 0.99
    assert config.rewards == {"floor": 0.01, "elite": 0.02, "boss": 0.1, "win": 1.0}


def test_full_budget_and_bernstein_exposure():
    config = Config()
    levels = curriculum(config)
    assert len(levels) == 1_302_080
    assert len(levels) / config.groups == 40_690
    assert levels[0] == 0 and levels[-1] == 10
    assert np.array_equal(levels, curriculum(replace(config, policy="silent", size="large")))
    assert not np.array_equal(levels, curriculum(replace(config, seed=1)))
    assert sum(decisions_by_level(config, levels)) == DEFAULT_BUDGET
    assert DEFAULT_BUDGET // 6 == 166_666_240
    assert len(POLICIES) * 3 * DEFAULT_BUDGET == 20_999_946_240
    # Check both the uniform integral and the distribution at intermediate progress.
    for i, chunk in enumerate(np.array_split(levels, 20)):
        assert abs(chunk.mean() - (0.25 + 0.5 * i)) < 0.05
    np.testing.assert_allclose(np.bincount(levels) / len(levels), 1 / 11, atol=0.002)


def test_schedule_is_locked_before_the_first_update(tmp_path):
    cfg = Config(horizon=2, budget=240)
    schedule = plan(cfg, tmp_path)
    for policy in POLICIES:
        assert np.array_equal(plan(replace(cfg, policy=policy), tmp_path), schedule)
    with pytest.raises(ValueError, match="settings changed"):
        plan(replace(cfg, budget=480), tmp_path)
    np.save(tmp_path / "levels.npy", schedule[::-1])
    with pytest.raises(ValueError, match="curriculum"):
        plan(cfg, tmp_path)


@pytest.mark.parametrize("budget", [0, 768, 1537, 1_000_000_000])
def test_reject_fractional_or_single_group(budget):
    with pytest.raises(ValueError):
        Config(budget=budget)


@pytest.mark.parametrize("field", ["lr", "entropy_coef"])
@pytest.mark.parametrize("value", [-0.001, float("inf"), float("nan")])
def test_reject_invalid_ppo_coefficients(field, value):
    with pytest.raises(ValueError, match="finite and nonnegative"):
        Config(**{field: value})


def test_matched_levels_and_no_slot_aliasing():
    levels = np.array([3, 8, 3, 4, 0, 8], dtype=np.uint8)
    for policy in POLICIES:
        cfg = Config(policy=policy)
        assignments = slots(cfg, levels)
        assert len({i for i, _, _ in assignments}) == 6 * len(levels)
        assert [k for _, _, k in assignments] == np.repeat(levels, 6).tolist()
        for level in set(levels):
            characters = [c for _, c, k in assignments if k == level]
            if policy == "generalist":
                assert set(characters) == set(range(6))
                assert np.ptp(np.bincount(characters)) == 0
            else:
                assert set(characters) == {CHARACTERS.index(policy)}


def test_seed_domains_and_permutation():
    a, b = Seeds(10), Seeds(10, evaluation=True)
    train = {a.next() for _ in range(20_000)}
    evaluation = {b.next() for _ in range(20_000)}
    assert max(train) < SEED_SPACE <= min(evaluation) <= max(evaluation) < 2**31
    assert len(train) == len(evaluation) == 20_000
    assert not train.intersection(evaluation)


def test_planner_counts_one_shared_policy_only_once():
    four = project([2500], 4, single=True)
    assert four["wall_days"] == pytest.approx(4.629618, rel=1e-5)
    assert four["device_hours"] == 4 * four["wall_hours"]
    matrix = project([4000, 2000, 1000], 4)
    assert matrix["wall_days"] == pytest.approx(37.61564, abs=1e-4)
    assert len(set(functools.reduce(operator.iadd, matrix["device_queues"], []))) == 21
    with pytest.raises(ValueError):
        project([1, 2, 3], 4, single=True)
    with pytest.raises(ValueError):
        project([1, 0, 3], 4)
