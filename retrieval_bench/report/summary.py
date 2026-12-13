"""Aggregate per-query scores into means with bootstrap confidence intervals.

Reporting is split out of the harness so a run can be consumed either as a
markdown table or as JSON with intervals intact.
"""

from __future__ import annotations

import json
import random
from collections.abc import Mapping, Sequence

DEFAULT_RESAMPLES = 1000
ALPHA = 0.05


def means(rows: Sequence[Mapping[str, float]]) -> dict[str, float]:
    if not rows:
        raise ValueError("no queries evaluated")
    names = list(rows[0])
    return {name: sum(row[name] for row in rows) / len(rows) for name in names}


def bootstrap_ci(
    values: Sequence[float],
    resamples: int = DEFAULT_RESAMPLES,
    seed: int = 0,
    alpha: float = ALPHA,
) -> tuple[float, float]:
    """Percentile bootstrap interval of the mean.

    The seed keeps intervals stable across runs of the same split.
    """
    if not values:
        raise ValueError("no values to resample")
    rng = random.Random(seed)
    size = len(values)
    draws = sorted(
        sum(rng.choices(values, k=size)) / size for _ in range(max(resamples, 1))
    )
    low = draws[int(alpha / 2 * len(draws))]
    high = draws[min(int((1 - alpha / 2) * len(draws)), len(draws) - 1)]
    return low, high


def summarise(
    rows: Sequence[Mapping[str, float]],
    resamples: int = DEFAULT_RESAMPLES,
    seed: int = 0,
) -> dict[str, dict[str, float]]:
    """Mean plus interval per metric, keyed by metric name."""
    point = means(rows)
    out: dict[str, dict[str, float]] = {}
    for name, value in point.items():
        low, high = bootstrap_ci([row[name] for row in rows], resamples, seed)
        out[name] = {"mean": value, "low": low, "high": high}
    return out


def render_markdown(
    summary: Mapping[str, Mapping[str, float]], k: int, queries: int
) -> str:
    lines = [
        f"{queries} queries, k={k}",
        "",
        "| metric | mean | 95% CI |",
        "| --- | --- | --- |",
    ]
    lines.extend(
        f"| {name}@{k} | {stats['mean']:.4f} | [{stats['low']:.4f}, {stats['high']:.4f}] |"
        for name, stats in summary.items()
    )
    return "\n".join(lines)


def to_json(
    summary: Mapping[str, Mapping[str, float]],
    k: int,
    queries: int,
    seed: int,
    resamples: int,
) -> str:
    payload = {
        "k": k,
        "queries": queries,
        "seed": seed,
        "resamples": resamples,
        "metrics": {name: dict(stats) for name, stats in summary.items()},
    }
    return json.dumps(payload, indent=2, sort_keys=True) + "\n"
