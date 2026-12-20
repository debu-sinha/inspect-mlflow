"""Regression tests for named, paired comparisons."""

from __future__ import annotations

from math import inf, nan

import pytest
from inspect_ai.log import EvalResults

from inspect_mlflow import compare_evals, compare_multi
from inspect_mlflow.comparison._multi import _exact_mcnemar, _holm
from tests.test_comparison import _make_eval_log, _make_sample


def _run(*values):
    return _make_eval_log(
        samples=[_make_sample(i, scores={"acc": value}) for i, value in enumerate(values)]
    )


def test_holm_preserves_pair_identity():
    # Ordering example from the discussion on #16.
    pairs = [("base", name) for name in "abcd"]
    raw = dict(zip(pairs, [0.04, 0.01, 0.03, 0.02], strict=True))
    adjusted = _holm(raw)
    assert [adjusted[p] for p in pairs] == pytest.approx([0.06, 0.04, 0.06, 0.06])
    assert _holm({pairs[0]: 0.6, pairs[1]: 0.6}) == {pairs[0]: 1, pairs[1]: 1}


def test_fixed_baseline_and_all_pairs_use_different_families():
    # Every log has the same model name. The baseline is neither first nor best.
    logs = {
        "six": _run(*("C" * 6 + "II")),
        "base": _run(*("I" * 8)),
        "eight": _run(*("C" * 8)),
        "zero": _run(*("I" * 8)),
        "one": _run(*("I" * 7 + "C")),
    }
    fixed = compare_multi(logs, scorer="acc", baseline="base")
    assert fixed.sample_count == 8
    assert list(fixed.leaderboard) == ["eight", "six", "one", "base", "zero"]
    assert fixed.leaderboard["six"] == 0.75
    assert list(fixed.comparisons) == [("base", name) for name in logs if name != "base"]
    best = fixed.comparisons["base", "eight"]
    assert best.method == "exact_mcnemar"
    assert best.p_value == 2 / 256
    assert best.adjusted_p_value == 4 * 2 / 256
    assert best.significant
    six = fixed.comparisons["base", "six"]
    assert six.delta == 0.75
    assert six.p_value == 2 / 64
    assert six.adjusted_p_value == 3 * 2 / 64
    assert not six.significant
    assert fixed.comparisons["base", "zero"].p_value == 1

    all_pairs = compare_multi(logs, scorer="acc", baseline=None)
    assert len(all_pairs.comparisons) == 10
    assert all_pairs.leaderboard == fixed.leaderboard
    assert all_pairs.comparisons["six", "base"].delta == -six.delta
    assert all_pairs.comparisons["base", "eight"].adjusted_p_value == 10 * 2 / 256
    assert not all_pairs.comparisons["base", "eight"].significant


def test_binary_discordance_tails():
    assert _exact_mcnemar([0, 1], [1, 0]) == 1
    # One loss and five wins. The lower tail includes both zero and one.
    assert _exact_mcnemar([0] + [1] * 5, [1] + [0] * 5) == 2 * (1 + 6) / 64
    assert _exact_mcnemar([1] * 1500, [1] * 1500) == 1


def test_align_before_testing_and_normalize_numeric_ids():
    first = _run(*(6 * [1] + 6 * [0]))
    second = _run(*(10 * [1] + 2 * [0]))
    second.samples.reverse()
    second.samples[0].id = "11"
    logs = {"a": first, "b": second}
    pair = compare_multi(logs, scorer="acc", baseline="a").comparisons["a", "b"]
    assert pair.p_value == 2 / 16  # Four wins, no losses after realignment.
    second.samples[0].id = "0"
    with pytest.raises(ValueError, match="duplicate"):
        compare_multi(logs, scorer="acc", baseline="a")


def test_both_apis_preserve_distinct_inspect_ids():
    # Inspect records by (str(id), epoch). Padded IDs can have different outcomes.
    ids = ["1", "01", "001", "²", "\u0661", "-1", "-0", "0", "1_0", "+1", " 1", "8" * 5000]
    first = _make_eval_log(samples=[_make_sample(i, scores={"acc": 0}) for i in ids])
    second = _make_eval_log(
        samples=[
            _make_sample(int(i) if i in ("1", "-1", "0") else i, scores={"acc": int(i == "01")})
            for i in reversed(ids)
        ]
    )
    pair = compare_evals(first, second)
    assert pair.aligned_count == len(ids)
    assert pair.new_count == pair.missing_count == 0
    assert [s.id for s in pair.improvements] == ["01"]
    assert {str(s.id) for s in pair.samples} == set(ids)
    result = compare_multi({"a": first, "b": second}, scorer="acc", baseline="a")
    assert result.sample_count == len(ids)
    assert result.comparisons["a", "b"].delta == 1 / len(ids)


@pytest.mark.parametrize("duplicate", ["baseline", "candidate"])
def test_compare_evals_rejects_ambiguous_ids_in_one_epoch(duplicate):
    logs = {"baseline": _run(0, 1), "candidate": _run(1, 0)}
    logs[duplicate].samples.append(_make_sample("1", scores={"acc": 0}))
    with pytest.raises(ValueError, match=f"Duplicate sample in {duplicate}.*epoch 1"):
        compare_evals(**logs)


def test_continuous_scores_are_paired_and_reproducible():
    logs = {"a": _run(0.1, 0.3, "P"), "b": _run("0.2", 0.4, 0.6)}
    result = compare_multi(logs, scorer="acc", baseline="a")
    pair = result.comparisons["a", "b"]
    assert pair.method == "permutation"
    assert pair.delta == pytest.approx(0.1)
    assert pair.adjusted_p_value == pair.p_value
    assert pair.p_value == pytest.approx(0.25, abs=0.02)
    logs["a"].samples.reverse()
    assert compare_multi(logs, scorer="acc", baseline="a") == result


@pytest.mark.parametrize("bad", [nan, inf, "unknown", {"component": 1}, [0, 1]])
def test_invalid_scores_never_become_zero(bad):
    with pytest.raises(ValueError, match="valid scalar"):
        compare_multi({"a": _run(1), "b": _run(bad)}, scorer="acc", baseline=None)


def test_reject_incomplete_or_incompatible_panels():
    logs = {"a": _run(1, 0), "b": _run(0, 0)}
    with pytest.raises(ValueError, match="valid scalar"):
        compare_multi(logs, scorer="missing", baseline=None)
    logs["b"].samples[1].epoch = 2
    with pytest.raises(ValueError, match="epochs"):
        compare_multi(logs, scorer="acc", baseline=None)
    logs["b"].samples[1].id = 0
    with pytest.raises(ValueError, match="repeated epoch"):
        compare_multi(logs, scorer="acc", baseline=None)
    logs["b"] = _run(0)
    with pytest.raises(ValueError, match="sample IDs"):
        compare_multi(logs, scorer="acc", baseline=None)
    logs["b"] = _run(0, 0)
    logs["b"].eval.task = "other"
    with pytest.raises(ValueError, match="same task"):
        compare_multi(logs, scorer="acc", baseline=None)
    logs["b"].status = "error"
    with pytest.raises(ValueError, match="successful log"):
        compare_multi(logs, scorer="acc", baseline=None)


def test_matching_partial_logs_do_not_count_as_complete():
    logs = {"a": _run(1, 0), "b": _run(0, 0)}
    for log in logs.values():
        log.results = EvalResults(total_samples=3, completed_samples=2, scores=[])
    with pytest.raises(ValueError, match="planned and completed"):
        compare_multi(logs, scorer="acc", baseline="a")


def test_require_a_valid_family():
    logs = {"a": _run(1), "b": _run(0)}
    with pytest.raises(ValueError, match="two named"):
        compare_multi({"a": logs["a"]}, scorer="acc", baseline="a")
    with pytest.raises(ValueError, match="baseline"):
        compare_multi(logs, scorer="acc", baseline="missing")
    for alpha in (0, 1, nan):
        with pytest.raises(ValueError, match="significance"):
            compare_multi(logs, scorer="acc", baseline="a", significance=alpha)
