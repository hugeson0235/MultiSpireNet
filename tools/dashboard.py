"""Serve a private training dashboard or write a self-contained snapshot."""

import argparse
import csv
import json
import math
import os
import subprocess
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from tempfile import NamedTemporaryFile

TEMPLATE = Path(__file__).with_suffix(".html")
WINDOW = 10
INTERVAL = 10


def read_rows(log: Path) -> list[dict]:
    # A trainer can append a partial line, or truncate to a checkpoint on resume.
    with log.open("rb") as stream:
        return [json.loads(line) for line in stream if line.endswith(b"\n")]


def ratio(total, count):
    return total / count if count else None


def measures(rows: list[dict]) -> list:
    """A single update or a window. Weight game metrics by finished games."""
    games = sum(row["episodes"] for row in rows)
    outcomes = games - sum(row.get("stalemates", 0) for row in rows)
    totals = []
    for key in ("episode_floors", "episode_decisions"):
        if all(key in row for row in rows):
            totals.append(ratio(sum(row[key] for row in rows), games))
        else:
            totals.append(None)
    speed = sum(row["rollout_decisions"] for row in rows) / sum(
        row["rollout_seconds"] + row["optimization_seconds"] for row in rows
    )
    return [
        *totals,
        ratio(100 * sum(row["wins"] for row in rows), outcomes),
        round(speed, 2),
        *(sum(row[key] for row in rows) / len(rows) for key in ("approx_kl", "entropy")),
    ]


def summarize(rows: list[dict]) -> dict:
    if not rows:
        return {}
    n = len(rows)
    # Bound the page size on billion-decision runs. Keep every recent point.
    stride = math.ceil(n / 700)
    indices = sorted(set(range(0, n, stride)) | set(range(max(0, n - 200), n)))
    points = []
    for i in indices:
        row = rows[i]
        window = rows[max(0, i + 1 - WINDOW) : i + 1]
        points.append([row["update"], row["decisions"], measures([row]), measures(window)])

    counts = {
        key: sum(row.get(key, 0) for row in rows)
        for key in ("episodes", "elites", "bosses", "wins", "stalemates", "kl_stop")
    }
    last = rows[-1]
    # Include checkpoint time and any breaks in the recent wall-clock pace.
    first = rows[max(0, n - 101)]
    seconds = (last.get("timestamp") or 0) - (first.get("timestamp") or 0)
    rate = last["mean_decisions_per_second"]
    if first.get("timestamp") and seconds > 0:
        rate = (last["decisions"] - first["decisions"]) / seconds
    return {
        "points": points,
        "stride": stride,
        "window": WINDOW,
        "last": last,
        "counts": counts,
        "overall": measures(rows),
        "eta_seconds": ratio(last["budget"] - last["decisions"], rate),
    }


def gpu_status():
    query = "name,utilization.gpu,memory.used,memory.total"
    try:
        result = subprocess.run(
            ["nvidia-smi", f"--query-gpu={query}", "--format=csv,noheader,nounits"],
            check=True,
            capture_output=True,
            text=True,
            timeout=3,
        )
        return list(csv.reader(result.stdout.splitlines(), skipinitialspace=True))
    except (OSError, subprocess.SubprocessError):
        return []


def render(template: str, data: dict) -> bytes:
    # The directory name and manifest may contain arbitrary text.
    encoded = json.dumps(data, allow_nan=False, separators=(",", ":")).replace("<", "\\u003c")
    return template.replace("/*RUN_DATA*/", encoded).encode()


class Monitor:
    def __init__(self, run: Path):
        self.run = run
        self.manifest = json.loads((run.parent.parent / "experiment.json").read_text())
        self.template = TEMPLATE.read_text()
        self.version = None
        self.summary = {}
        self.responses = {}

    def refresh(self):
        log = self.run / "metrics.jsonl"
        metadata = log.stat() if log.exists() else None
        version = (metadata.st_ino, metadata.st_size, metadata.st_mtime_ns) if metadata else None
        if version != self.version:
            self.summary = summarize(read_rows(log)) if version else {}
            self.version = version
        checkpoint = self.run / "latest.pt"
        data = {
            "run": self.run.parent.parent.name,
            "size": self.run.parent.name,
            "policy": self.run.name,
            "config": self.manifest["config"],
            "rewards": self.manifest["rewards"],
            "rule": self.manifest.get("reward_rule", "additive"),
            "updates": self.manifest["updates_per_policy"],
            "checkpoint": checkpoint.stat().st_mtime if checkpoint.exists() else None,
            "generated": time.time(),
            "gpu": gpu_status(),
            **self.summary,
        }
        self.responses = {
            "/": ("text/html", render(self.template, {**data, "live": True})),
            "/data.json": ("application/json", json.dumps(data, allow_nan=False).encode()),
        }
        with NamedTemporaryFile(dir=self.run, delete=False) as output:
            output.write(render(self.template, data))
        os.replace(output.name, self.run / "progress.html")


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        host = self.headers.get("Host", "").split(":")[0]
        if host not in {"localhost", "127.0.0.1"}:
            return self.send_error(403)
        entry = self.server.monitor.responses.get(self.path)
        if entry is None:
            return self.send_error(404)
        content_type, content = entry
        self.send_response(200)
        self.send_header("Content-Type", content_type + "; charset=utf-8")
        self.send_header("Content-Length", str(len(content)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Frame-Options", "DENY")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        self.wfile.write(content)

    def log_message(self, *args):
        pass


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path, help="Policy directory containing metrics.jsonl")
    parser.add_argument("--port", type=int, default=6006)
    parser.add_argument("--once", action="store_true", help="Write progress.html and exit")
    args = parser.parse_args()
    monitor = Monitor(args.run.resolve())
    monitor.refresh()
    if args.once:
        return
    with ThreadingHTTPServer(("127.0.0.1", args.port), Handler) as server:
        server.monitor = monitor
        print(f"Dashboard on http://127.0.0.1:{server.server_port}", flush=True)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        try:
            while True:
                time.sleep(INTERVAL)
                try:
                    monitor.refresh()
                except (OSError, ValueError, KeyError) as error:
                    print(f"Could not refresh dashboard: {error}", flush=True)
        except KeyboardInterrupt:
            server.shutdown()


if __name__ == "__main__":
    main()
