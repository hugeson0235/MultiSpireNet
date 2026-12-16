import json
from pathlib import Path

import pytest


@pytest.fixture
def dashboard(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    from tools import dashboard

    monkeypatch.setattr(dashboard, "gpu_status", list)
    return dashboard


def row(update):
    return {
        "update": update,
        "decisions": 100 * update,
        "budget": 1_000_000,
        "rollout_decisions": 100,
        "rollout_seconds": 1,
        "optimization_seconds": 1,
        "mean_decisions_per_second": 50,
        "timestamp": 100 + update * 4,
        "episodes": 2,
        "episode_floors": 10,
        "episode_decisions": 110,
        "wins": 0,
        "stalemates": 0,
        "approx_kl": 0.001,
        "entropy": 1.2,
    }


def test_rolling_games_and_wall_time(dashboard):
    rows = [row(1), row(2)]
    rows[0].update(episodes=3, episode_floors=24, episode_decisions=190, wins=1, stalemates=1)
    data = dashboard.summarize(rows)
    assert data["overall"][:4] == [34 / 5, 60, 25, 50]
    assert data["points"][-1][3] == data["overall"]
    assert data["eta_seconds"] == (1_000_000 - 200) / 25
    rows[0]["episodes"] = 0
    rows[0]["stalemates"] = 0
    assert dashboard.measures(rows[:1])[:3] == [None, None, None]
    del rows[1]["episode_floors"]
    assert dashboard.measures(rows)[0] is None


def test_large_run_preserves_recent_windows(dashboard):
    rows = [row(i) for i in range(1, 2501)]
    rows[-11]["episode_floors"] = 42
    rows[-1]["episode_floors"] = 20
    points = dashboard.summarize(rows)["points"]
    assert len(points) <= 900
    assert [p[0] for p in points[-200:]] == list(range(2301, 2501))
    assert points[-1][2][0] == 10
    assert points[-1][3][0] == 5.5


def test_snapshot_and_log_repair(tmp_path, dashboard):
    manifest = {"config": {}, "rewards": {}, "updates_per_policy": 2}
    (tmp_path / "experiment.json").write_text(json.dumps(manifest))
    run = tmp_path / "large" / "generalist"
    run.mkdir(parents=True)
    monitor = dashboard.Monitor(run)
    monitor.refresh()
    assert "last" not in json.loads(monitor.responses["/data.json"][1])
    log = run / "metrics.jsonl"
    line = json.dumps(row(1)) + "\n"
    log.write_text(line + json.dumps(row(2)) + "\n")
    monitor.refresh()
    assert monitor.summary["last"]["update"] == 2
    log.write_text(line + '{"update":')
    monitor.refresh()
    assert monitor.summary["last"]["update"] == 1
    assert b'"live":true' in monitor.responses["/"][1]
    snapshot = (run / "progress.html").read_bytes()
    assert b'"live":true' not in snapshot and b"/*RUN_DATA*/" not in snapshot
    assert b"</script>" not in dashboard.render("/*RUN_DATA*/", {"run": "</script>"})
