"""Translate measured end-to-end rates to wall time. No hardware-specific speed table."""

import math

from .experiment import DEFAULT_BUDGET, POLICIES
from .model import SIZES


def project(
    rates: list[float], devices: int, budget: int = DEFAULT_BUDGET, *, single: bool = False
) -> dict:
    if devices <= 0 or budget <= 0 or any(not math.isfinite(r) or r <= 0 for r in rates):
        raise ValueError("positive device count, decision budget and rates required")
    if single:
        if len(rates) != 1:
            raise ValueError("a single policy requires one aggregate decisions/s rate")
        hours = budget / rates[0] / 3600
        return {
            "decisions": budget,
            "aggregate_decisions_per_second": rates[0],
            "wall_hours": hours,
            "wall_days": hours / 24,
            "device_hours": hours * devices,
        }
    if len(rates) != len(SIZES):
        raise ValueError("provide Small, Medium and Large rates per concurrent job")
    jobs = [
        (budget / rate / 3600, f"{size}/{policy}")
        for size, rate in zip(SIZES, rates, strict=True)
        for policy in POLICIES
    ]
    loads = [0.0] * devices
    queues = [[] for _ in loads]
    for hours, job in sorted(jobs, key=lambda job: -job[0]):
        index = min(range(devices), key=loads.__getitem__)
        loads[index] += hours
        queues[index].append(job)
    return {
        "decisions": budget * len(jobs),
        "rates_per_job": dict(zip(SIZES, rates, strict=True)),
        "wall_hours": max(loads),
        "wall_days": max(loads) / 24,
        "busy_device_hours": sum(loads),
        "reserved_device_hours": max(loads) * devices,
        "device_queues": queues,
    }
