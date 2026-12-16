import json
from dataclasses import asdict
from itertools import product

import pytest
import torch
from multispirenet import _native
from multispirenet.evaluation import compare, evaluate, panel, summarize
from multispirenet.experiment import ENGINE, POLICIES, Config, curriculum
from multispirenet.training import Trainer


def test_greedy_evaluation_plays_through_terminal_states(tmp_path):
    config = Config(size="small", horizon=4, budget=48)
    path = tmp_path / "diagnostic.pt"
    trainer = Trainer(config, curriculum(config), torch.device("cpu"), 2)
    # Tie every legal logit so greedy play takes the first action, avoiding
    # arbitrary reopen/cancel loops from a randomly initialized policy.
    with torch.no_grad():
        trainer.policy.actor.weight.zero_()
        trainer.policy.kind_bias.weight.zero_()
    trainer.save(path)
    report = evaluate(path, torch.device("cpu"), games=1, seed=100, batch_size=12, workers=2)
    assert len(report["runs"]) == 66
    assert report["summary"]["won"] + report["summary"]["lost"] == 66
    assert len(report["summary"]["by_cell"]) == 66
    assert all(r["decisions"] == r["engine_steps"] > 0 for r in report["runs"])
    assert report["trained_decisions"] == 0
    first = report["runs"][0]
    (replay,) = _native.Batch(1).reset(
        [(0, first["seed"], first["character"], first["level"], [0] * first["decisions"])]
    )
    assert (replay.outcome, replay.completed) == (first["outcome"], first["floors"])


def test_unfinished_and_errors_are_not_losses():
    rows = [
        {"outcome": outcome, "floors": 1, "decisions": 8}
        for outcome in ("won", "lost", "error", "capped", "unfinished", "stalemate")
    ]
    result = summarize(rows)
    assert result["stalemates"] == 1
    assert result["win_rate"] == 0.5 and result["unfinished"] == 3 and result["errors"] == 1


def _reports(root):
    for policy in POLICIES:
        config = Config(policy=policy)
        rows = [
            {
                "character": ch,
                "level": k,
                "seed": seed,
                "outcome": "won" if policy == "silent" and k == 10 else "lost",
            }
            for ch, k, seed in product(set(config.characters), range(11), panel(1, 3))
        ]
        report = {
            "config": asdict(config),
            "engine": ENGINE,
            "schedule_sha256": "test",
            "games_per_cell": 3,
            "eval_seed": 1,
            "selector": "greedy",
            "trained_decisions": config.budget,
            "runs": rows,
        }
        path = root / (policy + ".json")
        path.write_text(json.dumps(report))
        yield path


def test_paired_results_and_missingness(tmp_path):
    paths = list(_reports(tmp_path))
    result = compare(paths)
    assert result["a10_difference"] == pytest.approx(1 / 6)
    assert result["macro_difference"] == pytest.approx(1 / 66)
    assert len(result["pairs"]) == 198
    changed = json.loads(paths[0].read_text())
    changed["runs"][-1]["outcome"] = "capped"
    paths[0].write_text(json.dumps(changed))
    result = compare(paths)
    assert result["incomplete_pairs"] == 1 and result["a10_difference"] is None
    changed["runs"].pop()
    paths[0].write_text(json.dumps(changed))
    with pytest.raises(ValueError, match="unmatched"):
        compare(paths)
