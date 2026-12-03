import numpy as np
import pytest

from quantbt.metrics import (
    annualized_return,
    annualized_volatility,
    calmar_ratio,
    max_drawdown,
)
from quantbt.report import format_report, summarize


def test_annualized_return_full_year():
    assert annualized_return([0.1, 0.1], periods_per_year=2) == pytest.approx(0.21)


def test_annualized_return_edge_cases():
    assert annualized_return([]) == 0.0
    assert annualized_return([-1.0, 0.5]) == -1.0


def test_volatility_and_short_input():
    assert annualized_volatility([0.01]) == 0.0
    assert annualized_volatility([0.01, -0.01], periods_per_year=1) == pytest.approx(0.0141421356)


def test_calmar():
    r = [0.1, -0.2, 0.05]
    expected = annualized_return(r) / abs(max_drawdown(r))
    assert calmar_ratio(r) == pytest.approx(expected)
    assert calmar_ratio([0.01, 0.02]) == 0.0  # no drawdown


def test_summarize_keys_and_format():
    stats = summarize([0.01, -0.02, 0.015, 0.0, -0.005])
    assert set(stats) == {
        "annualized_return", "annualized_volatility", "sharpe", "sortino",
        "max_drawdown", "max_drawdown_duration", "calmar", "var", "cvar",
        "win_rate", "profit_factor", "skewness", "excess_kurtosis", "tail_ratio",
        "omega", "ulcer_index",
    }  # fmt: skip
    text = format_report(stats)
    assert len(text.splitlines()) == len(stats)
    assert "sharpe" in text


def test_summarize_with_benchmark_adds_relative_stats():
    r = [0.01, -0.02, 0.015, 0.0, 0.03]
    stats = summarize(r, benchmark=r)
    assert stats["beta"] == pytest.approx(1.0)
    assert stats["alpha"] == pytest.approx(0.0, abs=1e-12)
    assert stats["information_ratio"] == 0.0
    assert stats["up_capture"] == pytest.approx(1.0)
    assert stats["down_capture"] == pytest.approx(1.0)
    assert "beta" not in summarize(r)


def test_summarize_risk_free_passed_to_ratios():
    import numpy as np

    from quantbt.report import summarize

    rng = np.random.default_rng(0)
    r = rng.normal(0.001, 0.01, 200)
    b = rng.normal(0.0005, 0.01, 200)
    plain = summarize(r, benchmark=b)
    rf = summarize(r, benchmark=b, risk_free=0.04)
    assert rf["sharpe"] < plain["sharpe"]
    assert rf["sortino"] < plain["sortino"]
    assert rf["alpha"] != plain["alpha"]
    assert rf["annualized_volatility"] == plain["annualized_volatility"]


def test_recovery_factor():
    from quantbt.metrics import max_drawdown, recovery_factor

    r = [0.10, -0.05, 0.02, -0.03, 0.06]
    total = 1.10 * 0.95 * 1.02 * 0.97 * 1.06 - 1
    assert recovery_factor(r) == pytest.approx(total / abs(max_drawdown(r)))
    assert recovery_factor([0.01, 0.02]) == 0.0  # no drawdown
    assert recovery_factor([]) == 0.0


def test_martin_ratio():
    from quantbt.metrics import annualized_return, martin_ratio, ulcer_index

    r = [0.10, -0.05, 0.02, -0.03, 0.06]
    assert martin_ratio(r) == pytest.approx(annualized_return(r) / ulcer_index(r))
    assert martin_ratio([0.01, 0.02]) == 0.0
    assert martin_ratio([]) == 0.0


def test_gain_to_pain_ratio():
    from quantbt.metrics import gain_to_pain_ratio

    r = [0.10, -0.05, 0.02, -0.03, 0.06]
    assert gain_to_pain_ratio(r) == pytest.approx(0.10 / 0.08)
    assert gain_to_pain_ratio([0.01, 0.02]) == float("inf")
    assert gain_to_pain_ratio([-0.01, 0.005]) == pytest.approx(-0.5)
    assert gain_to_pain_ratio([0.0, 0.0]) == 0.0
    assert gain_to_pain_ratio([]) == 0.0


def test_pain_index():
    from quantbt.metrics import pain_index, ulcer_index

    assert pain_index([]) == 0.0
    assert pain_index([0.01, 0.02]) == 0.0
    # equity 1.0, 0.9, 0.9 * 1.0 -> drawdowns 0, -0.1, -0.1 (first sample is the start)
    assert pain_index([-0.1, 0.0]) == pytest.approx((0 + 0.1 + 0.1) / 3)
    r = [0.10, -0.05, 0.02, -0.03, 0.06]
    assert 0 < pain_index(r) <= ulcer_index(r)


def test_payoff_ratio():
    from quantbt.metrics import payoff_ratio

    assert payoff_ratio([0.02, 0.04, -0.01, -0.03]) == pytest.approx(0.03 / 0.02)
    assert payoff_ratio([0.01, 0.02]) == float("inf")
    assert payoff_ratio([-0.01, 0.0]) == 0.0
    assert payoff_ratio([]) == 0.0


def test_kelly_fraction():
    from quantbt.metrics import kelly_fraction

    # W = 0.5, R = 2 -> 0.5 - 0.5 / 2
    assert kelly_fraction([0.02, -0.01, 0.02, -0.01, 0.0]) == pytest.approx(0.25)
    # no edge: negative fraction
    assert kelly_fraction([0.01, -0.02]) < 0
    assert kelly_fraction([0.01, 0.02]) == 1.0
    assert kelly_fraction([-0.01, 0.0]) == 0.0
    assert kelly_fraction([]) == 0.0


def test_burke_ratio():
    from quantbt.metrics import annualized_return, burke_ratio

    # two drawdown episodes: -10% then -20%, separated by a full recovery
    r = [-0.10, 0.1112, 0.05, -0.20, 0.30]
    eq = np.cumprod(1.0 + np.array(r))
    assert eq.min() < 1.0
    ann = annualized_return(r)
    dd1 = 0.9 / 1.0 - 1.0
    peak = max(1.0, eq[2])
    dd2 = eq[3] / peak - 1.0
    expected = ann / np.sqrt(dd1**2 + dd2**2)
    assert burke_ratio(r) == pytest.approx(expected, rel=1e-3)
    assert burke_ratio([0.01, 0.02]) == 0.0  # no drawdown
    assert burke_ratio([]) == 0.0


def test_burke_ratio_counts_unrecovered_drawdown():
    from quantbt.metrics import annualized_return, burke_ratio

    r = [0.10, -0.05, -0.05]
    eq = np.cumprod(1.0 + np.array(r))
    dd = eq[-1] / 1.10 - 1.0
    assert burke_ratio(r) == pytest.approx(annualized_return(r) / abs(dd))


def test_pain_ratio():
    from quantbt.metrics import annualized_return, pain_index, pain_ratio

    r = [0.10, -0.05, -0.05, 0.02]
    assert pain_ratio(r) == pytest.approx(annualized_return(r) / pain_index(r))
    assert pain_ratio([0.01, 0.02]) == 0.0  # no drawdown
    assert pain_ratio([]) == 0.0
