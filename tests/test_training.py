import struct
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from sts2net import _native
from sts2net.experiment import Config, curriculum
from sts2net.model import SIZES, Observation, Policy, collate
from sts2net.ppo import gae
from sts2net.training import Trainer, load, load_policy, train

CPU = torch.device("cpu")


def test_single_and_large_action_sets_share_a_batch_without_merging():
    def decode(count):
        # One token per candidate, all of the same action kind.
        data = b"".join(
            (
                struct.pack("<II", count, count),
                np.arange(count, dtype="<u4").tobytes(),
                np.ones(count, dtype="<u2").tobytes(),
                np.ones(count, dtype="<f2").tobytes(),
                np.arange(count, dtype="<u4").tobytes(),
                bytes([1]) * count,
            )
        )
        return Observation.decode(SimpleNamespace(data=data, choices=count), 0, 0)

    rows = [decode(1), decode(257)]
    inputs = collate(rows)
    torch.testing.assert_close(inputs.actions[1], torch.arange(1, 258))
    policy = Policy("small")
    logits, values = policy(inputs)
    assert logits.shape == (2, 257)
    assert logits[1].isfinite().all()
    dist = torch.distributions.Categorical(logits=logits)
    assert dist.probs[0, 0] == 1 and dist.entropy()[0] == 0
    assert dist.probs[1].gt(0).all()
    # The only legal action has probability one, but this state still trains the critic.
    (values[0] - 1).square().backward()
    assert policy.critic.weight.grad.abs().sum() > 0


@pytest.mark.parametrize("size", SIZES)
def test_cpu_forward_masks_padding_and_inputs(size):
    batch = _native.Batch(1)
    frames = batch.reset([(i, i, i, i * 2, []) for i in range(6)])
    for _ in range(6):
        frames = batch.step([(i, 0) for i in range(6)])
    rows = [Observation.decode(frame, i, i * 2) for i, frame in enumerate(frames)]
    assert len({f.choices for f in frames}) > 1
    policy = Policy(size).eval()
    with torch.inference_mode():
        logits, values = policy(collate(rows))
        single, scalar = policy(collate([rows[0]]))
    assert len(policy.blocks) == SIZES[size][1]
    assert torch.isfinite(values).all()
    for frame, row in zip(frames, logits, strict=True):
        assert row[: frame.choices].isfinite().all()
        assert row[frame.choices :].isneginf().all()
        assert 0 <= int(row.argmax()) < frame.choices
    torch.testing.assert_close(logits[0, : frames[0].choices], single[0], atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(values[:1], scalar, atol=1e-5, rtol=1e-5)


def test_gae_chunk_bootstrap_and_terminal_boundary():
    # First lane resets after index 1. The final large reward must not leak across it.
    rewards = torch.tensor([[0.01, 0.0], [1.0, 0.0], [5.0, 0.0]])
    ends = torch.tensor([[False, False], [True, False], [False, True]])
    values = torch.tensor([[0.3, 0.2], [0.5, 0.2], [0.7, 0.2]])
    adv, ret = gae(rewards, ends, values, torch.tensor([1.0, 3.0]), 0.5, 1.0)
    expected = torch.tensor([[0.51, 0.0], [1.0, 0.0], [5.5, 0.0]])
    torch.testing.assert_close(ret, expected)
    torch.testing.assert_close(adv, expected - values)


def test_exact_cpu_resume_with_unfinished_games(tmp_path):
    cfg = Config(size="small", horizon=12, groups=1, budget=216, minibatch=36)
    levels = curriculum(cfg)
    trainer = Trainer(cfg, levels, CPU, 1)
    first = trainer.train_one()
    assert first["bosses"] == 0
    assert 0 < first["single_option_decisions"] < first["decisions"]
    assert first["optimizer_samples"] == cfg.epochs * 72
    assert first["decisions"] == sum(first["decisions_by_level"]) == 72
    checkpoint = tmp_path / "state.pt"
    trainer.save(checkpoint)
    expected = trainer.train_one()
    resumed = Trainer(cfg, levels, CPU, 2)
    resumed.resume(checkpoint)
    actual = resumed.train_one()
    for key in ("policy_loss", "entropy", "value_loss", "approx_kl", "decisions_by_level"):
        assert expected[key] == actual[key]
    assert trainer.games.state() == resumed.games.state()
    for left, right in zip(trainer.policy.parameters(), resumed.policy.parameters(), strict=True):
        assert torch.equal(left, right)
    other = replace(cfg, budget=432)
    with pytest.raises(ValueError, match="same budget"):
        Trainer(other, curriculum(other), CPU, 1).resume(checkpoint)
    data = load(checkpoint)
    assert data["rewards"] == {"floor": 0.01, "win": 1.0}
    data["rewards"]["boss"] = 0.10
    torch.save(data, checkpoint)
    with pytest.raises(ValueError, match="reward"):
        resumed.resume(checkpoint)
    assert load_policy(checkpoint, CPU)[1] == cfg
    del data["rewards"]
    torch.save(data, checkpoint)
    with pytest.raises(ValueError, match="reward"):
        resumed.resume(checkpoint)
    assert load_policy(checkpoint, CPU)[1] == cfg
    data["engine"]["game"] = "other"
    torch.save(data, checkpoint)
    with pytest.raises(ValueError, match="engine"):
        load(checkpoint)


def test_pause_does_not_replan_or_round_final_rollout(tmp_path: Path):
    cfg = Config(size="small", horizon=4, groups=2, budget=72, minibatch=24)
    path = train(cfg, tmp_path, CPU, 1, resume=False, save_every=10, max_updates=1)
    policy, restored, steps, _ = load_policy(path, CPU)
    assert not policy.training and cfg == restored and steps == 48
    with pytest.raises(FileExistsError):
        train(cfg, tmp_path, CPU, 1, resume=False, save_every=10, max_updates=1)
    log = path.parent / "metrics.jsonl"
    original = log.read_text()
    log.write_text(original + "interrupted")
    train(cfg, tmp_path, CPU, 1, resume=True, save_every=10, max_updates=None)
    assert "interrupted" not in log.read_text()
    assert len(log.read_text().splitlines()) == 2
    assert load_policy(path, CPU)[2] == cfg.budget
    assert np.array_equal(load(path)["schedule"].numpy(), curriculum(cfg))


def test_bfloat16_forward_retains_float32_policy_and_value():
    frame = _native.Batch(1).reset([(0, 42, 3, 9, [])])[0]
    row = Observation.decode(frame, 3, 9)
    policy = Policy("small", bf16=True)
    scores, value = policy(collate([row]))
    assert scores.dtype == value.dtype == torch.float32
    (scores.mean() + value.mean()).backward()
    assert torch.isfinite(policy.actor.weight.grad).all()
