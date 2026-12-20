"""Compare a prespecified family of paired evaluation runs."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from itertools import combinations
from math import fsum, isfinite
from pathlib import Path
from typing import Literal

from inspect_ai.log import EvalLog

from inspect_mlflow.comparison._alignment import _sample_key
from inspect_mlflow.comparison._compare import _extract_score, _load_log
from inspect_mlflow.comparison._statistics import permutation_test


@dataclass(frozen=True)
class PairwiseComparison:
    """Mean difference (second minus first) and two-sided test for a named pair."""

    delta: float
    method: Literal["exact_mcnemar", "permutation"]
    p_value: float
    adjusted_p_value: float
    significant: bool


@dataclass
class MultiComparisonResult:
    """Descending mean scores and tests keyed by input labels, independent of rank."""

    scorer: str
    baseline: str | None
    sample_count: int
    significance: float
    leaderboard: dict[str, float]
    comparisons: dict[tuple[str, str], PairwiseComparison]


def compare_multi(
    logs: Mapping[str, str | Path | EvalLog],
    *,
    scorer: str,
    baseline: str | None,
    significance: float = 0.05,
) -> MultiComparisonResult:
    """Rank runs on one common sample set and apply Holm correction to one family.

    Args:
        logs: Two or more named logs for the same task, one score per sample ID.
        scorer: Prespecified scalar scorer. Higher scores rank first.
        baseline: A run label for baseline comparisons, or None for all unordered
            pairs in input order. Choose the family before inspecting the scores.
        significance: Family-wise significance level. A pair is significant when
            its adjusted p-value is below this threshold.

    Returns:
        Mean scores in descending order and a mapping of tested pairs to results.
        Tied scores keep input order. Deltas are second minus first.

    Raises:
        ValueError: If a run is incomplete, the sample sets differ, a scorer
            value is unavailable, or the comparison settings are invalid.
    """
    if len(logs) < 2:
        raise ValueError("Provide at least two named logs")
    if baseline is not None and baseline not in logs:
        raise ValueError(f"Unknown baseline: {baseline!r}")
    if not 0 < significance < 1:
        raise ValueError("significance must be between 0 and 1")

    scores: dict[str, list[float]] = {}
    task = None
    keys: list[tuple[int | str, int]] = []
    for label, source in logs.items():
        log = _load_log(source)
        panel = _panel(log, label, scorer)
        if not scores:
            task = log.eval.task
            # Fix the order of the seeded permutation test even for shuffled logs.
            keys = sorted(panel, key=lambda k: str(k[0]))
        elif log.eval.task != task or panel.keys() != set(keys):
            raise ValueError(f"{label!r} must have the same task and sample IDs and epochs")
        scores[label] = [panel[key] for key in keys]

    if baseline is None:
        pairs = list(combinations(scores, 2))
    else:
        pairs = [(baseline, label) for label in scores if label != baseline]

    means = {label: fsum(values) / len(keys) for label, values in scores.items()}
    raw: dict[tuple[str, str], float] = {}
    methods: dict[tuple[str, str], Literal["exact_mcnemar", "permutation"]] = {}
    for pair in pairs:
        first, second = pair
        a, b = scores[first], scores[second]
        if all(x in (0, 1) for values in (a, b) for x in values):
            methods[pair] = "exact_mcnemar"
            raw[pair] = _exact_mcnemar(a, b)
        else:
            methods[pair] = "permutation"
            raw[pair] = permutation_test(a, b).p_value

    adjusted = _holm(raw)
    comparisons = {
        pair: PairwiseComparison(
            delta=means[pair[1]] - means[pair[0]],
            method=methods[pair],
            p_value=raw[pair],
            adjusted_p_value=adjusted[pair],
            significant=adjusted[pair] < significance,
        )
        for pair in pairs
    }
    return MultiComparisonResult(
        scorer=scorer,
        baseline=baseline,
        sample_count=len(keys),
        significance=significance,
        leaderboard=dict(sorted(means.items(), key=lambda item: item[1], reverse=True)),
        comparisons=comparisons,
    )


def _panel(log: EvalLog, label: str, scorer: str) -> dict[tuple[int | str, int], float]:
    if log.status != "success" or not log.samples:
        raise ValueError(f"{label!r} requires a successful log with samples")
    if log.results is not None and not (
        log.results.total_samples == log.results.completed_samples == len(log.samples)
    ):
        raise ValueError(f"{label!r} must include all planned and completed samples")

    panel: dict[tuple[int | str, int], float] = {}
    seen: set[int | str] = set()
    for sample in log.samples:
        key = _sample_key(sample.id)
        if key in seen:
            raise ValueError(f"{label!r} has a duplicate sample ID or repeated epoch: {key!r}")
        seen.add(key)
        score = (sample.scores or {}).get(scorer)
        value = score.value if score is not None else None
        # Inspect's general converter silently maps unknown categories to zero.
        if isinstance(value, str) and value not in ("C", "I", "P", "N"):
            try:
                number = float(value)
            except ValueError:
                number = None
        else:
            number = _extract_score(sample, scorer)
        if (
            sample.error is not None
            or getattr(sample, "invalidation", None) is not None
            or number is None
            or not isfinite(number)
        ):
            raise ValueError(f"{label!r} needs a valid scalar {scorer!r} score for sample {key!r}")
        panel[key, sample.epoch] = number
    return panel


def _exact_mcnemar(a: list[float], b: list[float]) -> float:
    """Double the smaller Binomial(n, 1/2) tail among discordant samples."""
    wins = sum(x > y for x, y in zip(a, b, strict=True))
    losses = sum(x < y for x, y in zip(a, b, strict=True))
    if wins == losses:
        return 1.0
    n = wins + losses
    # Accumulate binomial coefficients exactly, rounding only the final ratio.
    term = tail = 1
    for k in range(1, min(wins, losses) + 1):
        term = term * (n - k + 1) // k
        tail += term
    return (2 * tail) / (1 << n)


def _holm(raw: dict[tuple[str, str], float]) -> dict[tuple[str, str], float]:
    """Apply Holm's step-down adjustment without losing the input pair keys."""
    adjusted = {}
    running_max = 0.0
    for rank, pair in enumerate(sorted(raw, key=raw.__getitem__)):
        running_max = max(running_max, (len(raw) - rank) * raw[pair])
        adjusted[pair] = min(1.0, running_max)
    return adjusted
