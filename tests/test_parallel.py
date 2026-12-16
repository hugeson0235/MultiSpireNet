"""An actual torchrun job, including a cold restart between global updates."""

import json
import os
import subprocess
import sys

import pytest
import torch
from multispirenet.training import load


@pytest.mark.slow
def test_distributed_global_budget_and_resume(tmp_path):
    def run(name, *args):
        root = tmp_path / name
        subprocess.run(
            [
                sys.executable,
                "-m",
                "torch.distributed.run",
                "--standalone",
                "--nproc-per-node=2",
                "-m",
                "multispirenet",
                "train",
                "--device",
                "cpu",
                "--threads",
                "1",
                "--workers",
                "1",
                "--size",
                "small",
                "--root",
                str(root),
                "--budget",
                "96",
                "--horizon",
                "4",
                "--groups",
                "2",
                "--minibatch",
                "24",
                *args,
            ],
            env={**os.environ, "OMP_NUM_THREADS": "1", "OMP_WAIT_POLICY": "PASSIVE"},
            timeout=180,
            check=True,
        )
        path = root / "small" / "generalist"
        metrics = [json.loads(line) for line in (path / "metrics.jsonl").read_text().splitlines()]
        return metrics, load(path / "latest.pt")

    first, state = run("resumed", "--max-updates", "1")
    assert len(first) == 1 and first[0]["decisions"] == 48
    assert len(state["ranks"]) == 2
    games = [r["games"] for r in state["ranks"]]
    assert len({lane["seed"] for g in games for lane in g["lanes"].values()}) == 12
    metrics, resumed = run("resumed", "--resume")
    _, baseline = run("uninterrupted")
    assert [m["decisions"] for m in metrics] == [48, 96]
    assert sum(metrics[-1]["decisions_by_level"]) == 96
    for r1, r2 in zip(resumed["ranks"], baseline["ranks"], strict=True):
        assert r1["games"] == r2["games"]
        assert torch.equal(r1["torch_rng"], r2["torch_rng"])
    for key, value in resumed["policy"].items():
        assert torch.equal(value, baseline["policy"][key])
