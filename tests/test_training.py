import json
import struct
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from multispirenet import _native
from multispirenet.experiment import Config, curriculum
from multispirenet.model import SIZES, Observation, Policy, collate
from multispirenet.ppo import gae
from multispirenet.training import Trainer, load, load_policy, train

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


@pytest.mark.parametrize("legacy", [False, True])
def test_exact_cpu_resume_with_unfinished_games(tmp_path, legacy):
    cfg = Config(size="small", horizon=12, groups=1, budget=216, minibatch=36)
    if legacy:
        cfg = replace(cfg, gamma=0.9999, encounter_rewards=False)
    levels = curriculum(cfg)
    trainer = Trainer(cfg, levels, CPU, 1)
    first = trainer.train_one()
    assert first["bosses"] == first["elites"] == 0
    assert first["reward_cents"] == first["floors"]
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
    if legacy:
        assert data["rewards"] == {"floor": 0.01, "win": 1.0}
        assert "encounter_rewards" not in data["config"]
    else:
        assert data["rewards"] == {"floor": 0.01, "elite": 0.02, "boss": 0.1, "win": 1.0}
        assert data.pop("reward_rule") == "highest_per_floor"
        torch.save(data, checkpoint)
        with pytest.raises(ValueError, match="reward rule"):
            resumed.resume(checkpoint)
        data["reward_rule"] = "highest_per_floor"
    data["rewards"]["boss"] = 0.30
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


def test_resume_preserves_legacy_objective_and_new_plan_uses_bonuses(tmp_path):
    from multispirenet.cli import _run, parser

    old = Config(
        size="small", budget=144, groups=1, horizon=12, gamma=0.9999, encounter_rewards=False
    )
    path = train(old, tmp_path, CPU, 1, resume=False, save_every=1, max_updates=1)
    args = ["--budget", "144", "--groups", "1", "--horizon", "12"]
    with pytest.raises(ValueError, match="settings changed"):
        _run(parser().parse_args(["plan", *args, "--root", str(tmp_path)]))
    cmd = ["train", *args, "--root", str(tmp_path), "--size", "small", "--threads", "1"]
    _run(parser().parse_args([*cmd, "--resume"]))
    _, cfg, decisions, _ = load_policy(path, CPU)
    assert cfg == old and decisions == old.budget
    assert load(path)["rewards"] == {"floor": 0.01, "win": 1.0}
    manifest = _run(parser().parse_args(["plan", *args, "--root", str(tmp_path / "fresh")]))
    assert manifest["config"]["gamma"] == 1 and manifest["config"]["gae_lambda"] == 0.99
    assert manifest["reward_rule"] == "highest_per_floor"
    assert manifest["rewards"] == {"floor": 0.01, "elite": 0.02, "boss": 0.1, "win": 1.0}


def test_pause_does_not_replan_or_round_final_rollout(tmp_path: Path):
    cfg = Config(size="small", horizon=4, groups=2, budget=72, minibatch=24)
    path = train(cfg, tmp_path, CPU, 1, resume=False, save_every=10, max_updates=1)
    policy, restored, steps, _ = load_policy(path, CPU)
    assert not policy.training and cfg == restored and steps == 48
    with pytest.raises(FileExistsError):
        train(cfg, tmp_path, CPU, 1, resume=False, save_every=10, max_updates=1)
    log = path.parent / "metrics.jsonl"
    original = log.read_text()
    assert json.loads(original)["timestamp"] > 0
    log.write_text(original + "interrupted")
    train(cfg, tmp_path, CPU, 1, resume=True, save_every=10, max_updates=None)
    assert "interrupted" not in log.read_text()
    assert len(log.read_text().splitlines()) == 2
    assert load_policy(path, CPU)[2] == cfg.budget
    assert np.array_equal(load(path)["schedule"].numpy(), curriculum(cfg))


def test_cli_ppo_options_apply_to_plan_training_and_resume(tmp_path):
    from multispirenet.cli import _run, parser

    args = [
        "--root",
        str(tmp_path),
        "--horizon",
        "4",
        "--groups",
        "1",
        "--budget",
        "48",
        "--minibatch",
        "12",
        "--lr",
        "1e-6",
        "--entropy-coef",
        "0.005",
    ]
    plan = _run(parser().parse_args(["plan", *args]))
    assert plan["config"]["lr"] == 1e-6
    assert plan["config"]["entropy_coef"] == 0.005
    cmd = ["train", *args, "--size", "small", "--threads", "1", "--max-updates", "1"]
    path = Path(_run(parser().parse_args(cmd))["checkpoint"])
    for position in (1, 2):
        state = load(path)
        assert state["position"] == position
        assert state["config"]["minibatch"] == 12
        assert state["config"]["entropy_coef"] == 0.005
        assert state["optimizer"]["param_groups"][0]["lr"] == state["config"]["lr"] == 1e-6
        if position == 1:
            with pytest.raises(ValueError, match="settings changed"):
                _run(parser().parse_args([*cmd, "--resume", "--lr", "1e-4"]))
            with pytest.raises(ValueError, match="checkpoint-tokens"):
                _run(parser().parse_args([*cmd, "--resume", "--checkpoint-tokens", "0"]))
            _run(parser().parse_args([*cmd, "--resume", "--checkpoint-tokens", "1"]))


@pytest.mark.parametrize("bf16", [False, True])
def test_activation_checkpointing_preserves_outputs_and_gradients(bf16):
    frames = _native.Batch(1).reset([(i, i, i, 0, []) for i in range(3)])
    inputs = collate([Observation.decode(frame, i, 0) for i, frame in enumerate(frames)])
    policy = Policy("small", bf16=bf16)
    calls = []
    policy.blocks[0].register_forward_pre_hook(lambda *_: calls.append(1))

    def step():
        calls.clear()
        policy.zero_grad(set_to_none=True)
        logits, values = policy(inputs)
        (logits[:, 0].mean() + values.mean()).backward()
        return [logits.detach(), values.detach(), *(p.grad for p in policy.parameters())]

    baseline = step()
    assert len(calls) == 1
    padded_tokens = inputs.entities.numel() + len(frames)
    policy.checkpoint_tokens = padded_tokens + 1
    step()
    assert len(calls) == 1
    policy.checkpoint_tokens = padded_tokens
    actual = step()
    assert len(calls) == 2
    for expected, observed in zip(baseline, actual, strict=True):
        torch.testing.assert_close(observed, expected, atol=0, rtol=0)


def test_bfloat16_forward_retains_float32_policy_and_value():
    frame = _native.Batch(1).reset([(0, 42, 3, 9, [])])[0]
    row = Observation.decode(frame, 3, 9)
    policy = Policy("small", bf16=True)
    scores, value = policy(collate([row]))
    assert scores.dtype == value.dtype == torch.float32
    (scores.mean() + value.mean()).backward()
    assert torch.isfinite(policy.actor.weight.grad).all()


def test_kl_at_stop_reports_rejected_minibatch(monkeypatch):
    from multispirenet import ppo

    class BinaryPolicy(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.scores = torch.nn.Parameter(torch.zeros(2))

        def forward(self, inputs):
            return self.scores.expand(len(inputs), 2), torch.zeros(len(inputs))

    monkeypatch.setattr(ppo, "collate", lambda rows, device: rows)
    model = BinaryPolicy()
    actions = torch.tensor([0, 1, 0, 1])
    rollout = ppo.Rollout(
        [None] * 4,
        actions,
        torch.full((4,), -np.log(2)),
        torch.tensor([1.0, -1.0, 1.0, -1.0]),
        torch.zeros(4),
        {},
    )
    config = Config(minibatch=2)
    stats = ppo.optimize(config, model, torch.optim.SGD(model.parameters(), lr=2.0), rollout)
    assert stats["kl_stop"] and stats["kl_at_stop"] > config.target_kl
    assert stats["optimizer_samples"] == 2
    assert stats["approx_kl"] == pytest.approx(0.0, abs=1e-7)
