"""Sample alignment across evaluation runs.

Aligns samples between two eval logs by (id, epoch) key, matching
Inspect's own retry logic at _eval/task/run.py.
"""

from __future__ import annotations

from dataclasses import dataclass
from logging import getLogger

from inspect_ai.log._log import EvalLog, EvalSample

logger = getLogger(__name__)


@dataclass
class AlignedSample:
    """A pair of samples aligned by (id, epoch)."""

    id: int | str
    epoch: int
    baseline: EvalSample | None
    candidate: EvalSample | None


def align_samples(
    baseline_log: EvalLog,
    candidate_log: EvalLog,
) -> list[AlignedSample]:
    """Align samples from two eval logs by (id, epoch).

    Samples are matched using the same (id, epoch) key that Inspect
    uses internally for eval retry sample reuse. Samples present in
    only one log are included with None for the missing side.

    Args:
        baseline_log: The baseline evaluation log.
        candidate_log: The candidate evaluation log.

    Returns:
        List of AlignedSample pairs, ordered by (id, epoch).

    Raises:
        ValueError: If a log contains two samples with the same ID text and epoch.
    """
    baseline_map = _index_samples(baseline_log, "baseline")
    candidate_map = _index_samples(candidate_log, "candidate")

    all_keys = sorted(
        set(baseline_map.keys()) | set(candidate_map.keys()),
        key=lambda k: (
            (0, k[0], "") if isinstance(k[0], int) else (1, 0, str(k[0])),
            k[1],
        ),
    )

    aligned: list[AlignedSample] = []
    for key in all_keys:
        sample_id, epoch = key
        aligned.append(
            AlignedSample(
                id=sample_id,
                epoch=epoch,
                baseline=baseline_map.get(key),
                candidate=candidate_map.get(key),
            )
        )

    baseline_only = sum(1 for a in aligned if a.candidate is None)
    candidate_only = sum(1 for a in aligned if a.baseline is None)
    matched = sum(1 for a in aligned if a.baseline is not None and a.candidate is not None)

    logger.info(
        "Aligned %d samples: %d matched, %d baseline-only, %d candidate-only",
        len(aligned),
        matched,
        baseline_only,
        candidate_only,
    )

    return aligned


def _index_samples(log: EvalLog, label: str) -> dict[tuple[int | str, int], EvalSample]:
    index: dict[tuple[int | str, int], EvalSample] = {}
    for sample in log.samples or []:
        key = (_sample_key(sample.id), sample.epoch)
        if key in index:
            raise ValueError(f"Duplicate sample in {label} for ID {key[0]!r}, epoch {key[1]}")
        index[key] = sample
    return index


def _sample_key(sample_id: int | str) -> int | str:
    """Match Inspect's str(id) identity while keeping numeric IDs in numeric order."""
    if isinstance(sample_id, int) or not sample_id.isascii():
        return sample_id
    # Conversion must preserve the exact spelling. For example, "01" and "1"
    # can identify two independent samples in the same Inspect log.
    try:
        number = int(sample_id)
        return number if str(number) == sample_id else sample_id
    except ValueError:
        # Includes text IDs longer than Python's integer conversion limit.
        return sample_id
