import numpy as np
import pytest

from quantbt.metrics import (
    cvar,
    excess_kurtosis,
    max_drawdown,
    sharpe_ratio,
    skewness,
    sortino_ratio,
    tail_ratio,
    value_at_risk,
)


def test_skewness_sign_and_degenerate():
    assert skewness([1, 1, 1, 10]) > 0
    assert skewness([-10, -1, -1, -1]) < 0
    assert skewness([1, 2, 3, 4, 5]) == pytest.approx(0.0)
    assert skewness([0.01, 0.02]) == 0.0
    assert skewness([0.01] * 5) == 0.0


def test_excess_kurtosis_known_values():
    # two-point symmetric distribution has kurtosis 1 -> excess -2
    assert excess_kurtosis([-1, 1, -1, 1]) == pytest.approx(-2.0)
    assert excess_kurtosis([1, 2, 3]) == 0.0
    assert excess_kurtosis([0.5] * 6) == 0.0


def test_tail_ratio():
    r = list(range(-10, 11))  # symmetric
    assert tail_ratio(r) == pytest.approx(1.0)
    assert tail_ratio([]) == 0.0
    assert tail_ratio([0.0, 0.0, 0.0]) == 0.0
    assert tail_ratio(list(range(-10, 21))) > 1.0
    with pytest.raises(ValueError):
        tail_ratio(r, percentile=40)


def test_sharpe_constant_returns_is_zero():
    assert sharpe_ratio([0.01] * 10) == 0.0


def test_max_drawdown_known_case():
    assert max_drawdown([0.1, -0.5, 0.2]) == pytest.approx(-0.5)


def test_empty_inputs():
    assert max_drawdown([]) == 0.0


def test_sortino_known_case():
    r = [0.02, -0.01, 0.03, -0.02]
    dd = (((0.01**2) + (0.02**2)) / 4) ** 0.5
    expected = (sum(r) / 4) / dd * (252**0.5)
    assert sortino_ratio(r) == pytest.approx(expected)


def test_sortino_no_downside_or_short_input_is_zero():
    assert sortino_ratio([0.01, 0.02, 0.03]) == 0.0
    assert sortino_ratio([-0.01]) == 0.0


def test_var_and_cvar_known_case():
    r = list(range(-10, 10))  # -10 .. 9, as percent-like units
    r = [x / 100 for x in r]
    assert value_at_risk(r, 0.95) == pytest.approx(0.0905)
    assert cvar(r, 0.95) == pytest.approx(0.10)
    assert cvar(r, 0.95) >= value_at_risk(r, 0.95)


def test_var_cvar_gains_only_and_empty():
    assert value_at_risk([0.01, 0.02, 0.03]) == 0.0
    assert cvar([0.01, 0.02, 0.03]) == 0.0
    assert value_at_risk([]) == 0.0
    assert cvar([]) == 0.0


def test_var_invalid_confidence():
    with pytest.raises(ValueError):
        value_at_risk([0.1], 1.0)
    with pytest.raises(ValueError):
        cvar([0.1], 0.0)


def test_max_drawdown_monotonic_gains_is_zero():
    assert max_drawdown([0.01, 0.02, 0.03]) == 0.0


def test_sharpe_risk_free_lowers_ratio():
    returns = [0.01, -0.005, 0.02, 0.0, 0.015]
    assert sharpe_ratio(returns, risk_free=0.05) < sharpe_ratio(returns)


def test_sharpe_single_observation_is_zero():
    assert sharpe_ratio([0.05]) == 0.0


def test_max_drawdown_duration():
    from quantbt.metrics import max_drawdown_duration

    assert max_drawdown_duration([]) == 0
    assert max_drawdown_duration([0.01, 0.02]) == 0
    # peak, then 3 periods below peak, recovery, then 1 period below
    assert max_drawdown_duration([0.1, -0.05, 0.01, 0.01, 0.1, -0.01]) == 3
    assert max_drawdown_duration([-0.01, -0.01, -0.01]) == 3


def test_profit_factor():
    from quantbt.metrics import profit_factor

    assert profit_factor([0.02, -0.01, 0.01, -0.01]) == pytest.approx(1.5)
    assert profit_factor([0.01, 0.02]) == float("inf")
    assert profit_factor([]) == 0.0
    assert profit_factor([-0.01]) == 0.0


def test_win_rate():
    from quantbt.metrics import win_rate

    assert win_rate([0.01, -0.02, 0.0, 0.03]) == pytest.approx(0.5)
    assert win_rate([]) == 0.0
    assert win_rate([0.0, 0.0]) == 0.0


def test_omega_ratio():
    from quantbt.metrics import omega_ratio

    assert omega_ratio([0.03, -0.01, 0.01, -0.01]) == pytest.approx(2.0)
    assert omega_ratio([0.02, -0.02], threshold=0.01) == pytest.approx(0.01 / 0.03)
    assert omega_ratio([0.01, 0.02]) == float("inf")
    assert omega_ratio([0.0, 0.0]) == 0.0
    assert omega_ratio([]) == 0.0


def test_ulcer_index():
    from quantbt.metrics import ulcer_index

    assert ulcer_index([]) == 0.0
    assert ulcer_index([0.01, 0.02, 0.03]) == 0.0
    # equity 1, 0.9, 0.9 -> drawdowns 0, -0.1, -0.1
    assert ulcer_index([-0.1, 0.0]) == pytest.approx(((0.01 + 0.01) / 3) ** 0.5)
    assert ulcer_index([-0.2, 0.0]) > ulcer_index([-0.1, 0.0])


def test_beta_alpha_information_ratio():
    from quantbt.metrics import alpha, beta, information_ratio

    b = [0.01, -0.02, 0.015, 0.0, 0.01]
    assert beta([2 * x for x in b], b) == pytest.approx(2.0)
    assert beta([0.01, 0.02], [0.01, 0.01]) == 0.0  # constant benchmark
    assert beta([0.01], [0.01]) == 0.0
    # r = 2b + 0.001 -> alpha = 0.001 per period
    r = [2 * x + 0.001 for x in b]
    assert alpha(r, b, periods_per_year=252) == pytest.approx(0.001 * 252)
    assert information_ratio(b, b) == 0.0
    assert information_ratio([x + 0.001 for x in b], b) == 0.0  # constant active return
    assert information_ratio([0.02, 0.0, 0.02, 0.0], [0.0] * 4) > 0


def test_benchmark_metrics_length_mismatch():
    from quantbt.metrics import alpha, beta, information_ratio

    for fn in (beta, alpha, information_ratio):
        with pytest.raises(ValueError):
            fn([0.01, 0.02], [0.01])


def test_rolling_volatility_and_sharpe_match_windowed_metrics():
    from quantbt.metrics import (
        annualized_volatility,
        rolling_sharpe,
        rolling_volatility,
        sharpe_ratio,
    )

    r = [0.01, -0.02, 0.015, 0.0, 0.03, -0.01]
    vol = rolling_volatility(r, 3)
    sh = rolling_sharpe(r, 3)
    assert len(vol) == len(sh) == len(r)
    assert np.isnan(vol[:2]).all() and np.isnan(sh[:2]).all()
    for i in range(2, len(r)):
        assert vol[i] == pytest.approx(annualized_volatility(r[i - 2 : i + 1]))
        assert sh[i] == pytest.approx(sharpe_ratio(r[i - 2 : i + 1]))


def test_rolling_metrics_edge_cases():
    from quantbt.metrics import rolling_sharpe, rolling_volatility

    assert len(rolling_sharpe([], 5)) == 0
    assert np.isnan(rolling_volatility([0.01, 0.02], 5)).all()  # shorter than window
    assert rolling_sharpe([0.01] * 5, 3)[-1] == 0.0  # constant returns
    for fn in (rolling_sharpe, rolling_volatility):
        with pytest.raises(ValueError):
            fn([0.01, 0.02, 0.03], 1)


def test_up_and_down_capture():
    from quantbt.metrics import down_capture, up_capture

    b = [0.02, -0.01, 0.04, -0.02]
    assert up_capture(b, b) == pytest.approx(1.0)
    assert down_capture(b, b) == pytest.approx(1.0)
    # Twice the benchmark's exposure scales both ratios (approximately, via compounding).
    lev = [2 * x for x in b]
    assert up_capture(lev, b) > 1.9
    assert down_capture(lev, b) > 1.9
    # A strategy that is flat when the benchmark falls captures none of the downside.
    protected = [x if x > 0 else 0.0 for x in b]
    assert down_capture(protected, b) == 0.0
    assert up_capture(protected, b) == pytest.approx(1.0)


def test_capture_edge_cases():
    from quantbt.metrics import down_capture, up_capture

    assert up_capture([], []) == 0.0
    assert up_capture([0.01, 0.02], [-0.01, -0.02]) == 0.0  # benchmark never rose
    assert down_capture([-0.01, -0.02], [0.01, 0.02]) == 0.0  # benchmark never fell
    with pytest.raises(ValueError):
        up_capture([0.01], [0.01, 0.02])


def test_rolling_max_drawdown_matches_windowed_max_drawdown():
    from quantbt.metrics import max_drawdown, rolling_max_drawdown

    r = np.array([0.02, -0.05, 0.01, -0.03, 0.04, 0.0, -0.02])
    out = rolling_max_drawdown(r, 4)
    assert np.isnan(out[:3]).all()
    for i in range(3, len(r)):
        assert out[i] == pytest.approx(max_drawdown(r[i - 3 : i + 1]))
    assert (out[3:] <= 0).all()


def test_rolling_max_drawdown_edge_cases():
    from quantbt.metrics import rolling_max_drawdown

    assert len(rolling_max_drawdown([], 3)) == 0
    assert np.isnan(rolling_max_drawdown([0.01, 0.02], 5)).all()
    assert rolling_max_drawdown([0.01] * 6, 3)[-1] == 0.0  # only gains
    with pytest.raises(ValueError):
        rolling_max_drawdown([0.01, 0.02], 1)


def test_rolling_sortino_matches_windowed_sortino():
    from quantbt.metrics import rolling_sortino, sortino_ratio

    r = np.array([0.02, -0.05, 0.01, -0.03, 0.04, 0.0, -0.02])
    out = rolling_sortino(r, 4, risk_free=0.01, target=-0.001)
    assert np.isnan(out[:3]).all()
    for i in range(3, len(r)):
        expected = sortino_ratio(r[i - 3 : i + 1], 252, 0.01, -0.001)
        assert out[i] == pytest.approx(expected)


def test_rolling_sortino_edge_cases():
    from quantbt.metrics import rolling_sortino

    assert len(rolling_sortino([], 3)) == 0
    assert np.isnan(rolling_sortino([0.01, 0.02], 5)).all()
    assert rolling_sortino([0.01] * 6, 3)[-1] == 0.0  # no downside
    with pytest.raises(ValueError):
        rolling_sortino([0.01, 0.02], 1)


def test_rolling_beta_matches_windowed_beta():
    from quantbt.metrics import beta, rolling_beta

    rng = np.random.default_rng(7)
    b = rng.normal(0, 0.01, 30)
    r = 1.5 * b + rng.normal(0, 0.002, 30)
    out = rolling_beta(r, b, 10)
    assert np.isnan(out[:9]).all()
    for i in range(9, 30):
        assert out[i] == pytest.approx(beta(r[i - 9 : i + 1], b[i - 9 : i + 1]))
    assert out[-1] == pytest.approx(1.5, abs=0.3)


def test_rolling_beta_edge_cases():
    from quantbt.metrics import rolling_beta

    assert len(rolling_beta([], [], 3)) == 0
    assert np.isnan(rolling_beta([0.01, 0.02], [0.01, 0.02], 5)).all()
    assert rolling_beta([0.01, 0.02, 0.03], [0.01] * 3, 3)[-1] == 0.0  # flat benchmark
    with pytest.raises(ValueError):
        rolling_beta([0.01, 0.02], [0.01, 0.02], 1)
    with pytest.raises(ValueError):
        rolling_beta([0.01, 0.02, 0.03], [0.01, 0.02], 2)


def test_rolling_alpha_matches_windowed_alpha():
    from quantbt.metrics import alpha, rolling_alpha

    r = [0.01, -0.02, 0.015, 0.003, -0.004, 0.02]
    b = [0.008, -0.01, 0.01, 0.002, -0.006, 0.012]
    out = rolling_alpha(r, b, 3)
    assert np.isnan(out[:2]).all()
    for i in range(2, len(r)):
        assert out[i] == pytest.approx(alpha(r[i - 2 : i + 1], b[i - 2 : i + 1]))


def test_rolling_alpha_validation():
    from quantbt.metrics import rolling_alpha

    with pytest.raises(ValueError):
        rolling_alpha([0.01, 0.02], [0.01], 2)
    with pytest.raises(ValueError):
        rolling_alpha([0.01, 0.02], [0.01, 0.02], 1)
    assert np.isnan(rolling_alpha([0.01, 0.02], [0.01, 0.02], 5)).all()


def test_rolling_information_ratio_matches_windowed_value():
    from quantbt.metrics import information_ratio, rolling_information_ratio

    r = [0.01, -0.02, 0.015, 0.003, -0.004, 0.02]
    b = [0.008, -0.01, 0.01, 0.002, -0.006, 0.012]
    out = rolling_information_ratio(r, b, 3)
    assert np.isnan(out[:2]).all()
    for i in range(2, len(r)):
        assert out[i] == pytest.approx(information_ratio(r[i - 2 : i + 1], b[i - 2 : i + 1]))


def test_rolling_information_ratio_validation_and_zero_tracking_error():
    from quantbt.metrics import rolling_information_ratio

    with pytest.raises(ValueError):
        rolling_information_ratio([0.01, 0.02], [0.01], 2)
    with pytest.raises(ValueError):
        rolling_information_ratio([0.01, 0.02], [0.01, 0.02], 1)
    assert np.isnan(rolling_information_ratio([0.01, 0.02], [0.01, 0.02], 5)).all()
    same = [0.01, -0.02, 0.03, 0.0]
    assert list(rolling_information_ratio(same, same, 2)[1:]) == [0.0, 0.0, 0.0]


def test_rolling_capture_matches_windowed_value():
    from quantbt.metrics import (
        down_capture,
        rolling_down_capture,
        rolling_up_capture,
        up_capture,
    )

    r = [0.01, -0.02, 0.015, 0.003, -0.004, 0.02]
    b = [0.008, -0.01, 0.01, 0.002, -0.006, 0.012]
    up = rolling_up_capture(r, b, 3)
    down = rolling_down_capture(r, b, 3)
    assert np.isnan(up[:2]).all() and np.isnan(down[:2]).all()
    for i in range(2, len(r)):
        assert up[i] == pytest.approx(up_capture(r[i - 2 : i + 1], b[i - 2 : i + 1]))
        assert down[i] == pytest.approx(down_capture(r[i - 2 : i + 1], b[i - 2 : i + 1]))


def test_rolling_capture_validation_and_one_sided_windows():
    from quantbt.metrics import rolling_down_capture, rolling_up_capture

    with pytest.raises(ValueError):
        rolling_up_capture([0.01, 0.02], [0.01], 2)
    with pytest.raises(ValueError):
        rolling_down_capture([0.01, 0.02], [0.01, 0.02], 1)
    assert np.isnan(rolling_up_capture([0.01, 0.02], [0.01, 0.02], 5)).all()
    # Benchmark never falls -> down capture is 0.0 in every full window.
    assert list(rolling_down_capture([0.01, -0.01, 0.02], [0.01, 0.02, 0.03], 2)[1:]) == [0.0, 0.0]


def test_rolling_calmar_matches_windowed_calmar():
    from quantbt.metrics import calmar_ratio, rolling_calmar

    r = np.array([0.02, -0.05, 0.01, -0.03, 0.04, 0.0, -0.02])
    out = rolling_calmar(r, 4, periods_per_year=52)
    assert np.isnan(out[:3]).all()
    for i in range(3, len(r)):
        assert out[i] == pytest.approx(calmar_ratio(r[i - 3 : i + 1], 52))


def test_rolling_calmar_edge_cases():
    from quantbt.metrics import rolling_calmar

    assert len(rolling_calmar([], 3)) == 0
    assert np.isnan(rolling_calmar([0.01, 0.02], 5)).all()
    assert rolling_calmar([0.01] * 6, 3)[-1] == 0.0  # no drawdown
    with pytest.raises(ValueError):
        rolling_calmar([0.01, 0.02], 1)


def test_rolling_value_at_risk_matches_windowed_var():
    from quantbt.metrics import rolling_value_at_risk, value_at_risk

    r = np.array([0.01, -0.03, 0.02, -0.01, 0.015, -0.02, 0.005, -0.04])
    out = rolling_value_at_risk(r, 4, confidence=0.9)
    assert np.isnan(out[:3]).all()
    for i in range(3, len(r)):
        assert out[i] == pytest.approx(value_at_risk(r[i - 3 : i + 1], 0.9))


def test_rolling_value_at_risk_edge_cases():
    from quantbt.metrics import rolling_value_at_risk

    assert len(rolling_value_at_risk([], 3)) == 0
    assert np.isnan(rolling_value_at_risk([0.01, 0.02], 5)).all()
    assert rolling_value_at_risk([0.01] * 6, 3)[-1] == 0.0  # quantile is a gain
    with pytest.raises(ValueError):
        rolling_value_at_risk([0.01, 0.02], 1)
    with pytest.raises(ValueError):
        rolling_value_at_risk([0.01, 0.02, 0.03], 2, confidence=1.0)


def test_rolling_cvar_matches_windowed_cvar():
    from quantbt.metrics import cvar, rolling_cvar

    r = np.array([0.01, -0.03, 0.02, -0.01, 0.015, -0.02, 0.005, -0.04])
    out = rolling_cvar(r, 4, confidence=0.9)
    assert np.isnan(out[:3]).all()
    for i in range(3, len(r)):
        assert out[i] == pytest.approx(cvar(r[i - 3 : i + 1], 0.9))


def test_rolling_cvar_edge_cases():
    from quantbt.metrics import rolling_cvar

    assert len(rolling_cvar([], 3)) == 0
    assert np.isnan(rolling_cvar([0.01, 0.02], 5)).all()
    assert rolling_cvar([0.01] * 6, 3)[-1] == 0.0  # tail is a gain
    with pytest.raises(ValueError):
        rolling_cvar([0.01, 0.02], 1)
    with pytest.raises(ValueError):
        rolling_cvar([0.01, 0.02, 0.03], 2, confidence=0.0)


def test_rolling_win_rate_matches_windowed_win_rate():
    from quantbt.metrics import rolling_win_rate, win_rate

    r = np.array([0.01, -0.02, 0.03, 0.0, 0.02, -0.01, 0.04])
    out = rolling_win_rate(r, 3)
    assert np.isnan(out[:2]).all()
    for i in range(2, len(r)):
        assert out[i] == pytest.approx(win_rate(r[i - 2 : i + 1]))


def test_rolling_win_rate_edge_cases():
    from quantbt.metrics import rolling_win_rate

    assert len(rolling_win_rate([], 3)) == 0
    assert np.isnan(rolling_win_rate([0.01, 0.02], 5)).all()
    assert rolling_win_rate([0.01] * 4, 2)[-1] == 1.0
    assert rolling_win_rate([-0.01] * 4, 2)[-1] == 0.0
    with pytest.raises(ValueError):
        rolling_win_rate([0.01, 0.02], 1)


def test_rolling_omega_ratio_matches_windowed_omega():
    from quantbt.metrics import omega_ratio, rolling_omega_ratio

    r = np.array([0.01, -0.02, 0.03, -0.01, 0.02, -0.01, 0.04])
    out = rolling_omega_ratio(r, 4, threshold=0.005)
    assert np.isnan(out[:3]).all()
    for i in range(3, len(r)):
        assert out[i] == pytest.approx(omega_ratio(r[i - 3 : i + 1], 0.005))


def test_rolling_omega_ratio_edge_cases():
    from quantbt.metrics import rolling_omega_ratio

    assert len(rolling_omega_ratio([], 3)) == 0
    assert np.isnan(rolling_omega_ratio([0.01, 0.02], 5)).all()
    assert rolling_omega_ratio([0.01] * 4, 2)[-1] == float("inf")
    assert rolling_omega_ratio([0.0] * 4, 2)[-1] == 0.0
    with pytest.raises(ValueError):
        rolling_omega_ratio([0.01, 0.02], 1)


def test_rolling_tail_ratio_matches_windowed_tail_ratio():
    from quantbt.metrics import rolling_tail_ratio, tail_ratio

    r = np.array([0.01, -0.02, 0.03, -0.01, 0.02, -0.01, 0.04, -0.03])
    out = rolling_tail_ratio(r, 5, percentile=90.0)
    assert np.isnan(out[:4]).all()
    for i in range(4, len(r)):
        assert out[i] == pytest.approx(tail_ratio(r[i - 4 : i + 1], 90.0))


def test_rolling_tail_ratio_edge_cases():
    from quantbt.metrics import rolling_tail_ratio

    assert len(rolling_tail_ratio([], 3)) == 0
    assert np.isnan(rolling_tail_ratio([0.01, 0.02], 5)).all()
    assert rolling_tail_ratio([0.01] * 4, 2)[-1] == pytest.approx(1.0)
    with pytest.raises(ValueError):
        rolling_tail_ratio([0.01, 0.02], 1)
    with pytest.raises(ValueError):
        rolling_tail_ratio([0.01, 0.02], 2, percentile=40.0)


def test_rolling_profit_factor_matches_windowed_profit_factor():
    from quantbt.metrics import profit_factor, rolling_profit_factor

    r = np.array([0.01, -0.02, 0.03, -0.01, 0.02, -0.01, 0.04])
    out = rolling_profit_factor(r, 4)
    assert np.isnan(out[:3]).all()
    for i in range(3, len(r)):
        assert out[i] == pytest.approx(profit_factor(r[i - 3 : i + 1]))


def test_rolling_profit_factor_edge_cases():
    from quantbt.metrics import rolling_profit_factor

    assert len(rolling_profit_factor([], 3)) == 0
    assert np.isnan(rolling_profit_factor([0.01, 0.02], 5)).all()
    assert rolling_profit_factor([0.01] * 4, 2)[-1] == float("inf")
    assert rolling_profit_factor([0.0] * 4, 2)[-1] == 0.0
    with pytest.raises(ValueError):
        rolling_profit_factor([0.01, 0.02], 1)


def test_rolling_skewness_matches_windowed_skewness():
    from quantbt.metrics import rolling_skewness, skewness

    r = np.array([0.01, -0.02, 0.03, -0.01, 0.02, -0.01, 0.04, -0.03])
    out = rolling_skewness(r, 5)
    assert np.isnan(out[:4]).all()
    for i in range(4, len(r)):
        assert out[i] == pytest.approx(skewness(r[i - 4 : i + 1]))


def test_rolling_skewness_edge_cases():
    from quantbt.metrics import rolling_skewness

    assert len(rolling_skewness([], 3)) == 0
    assert np.isnan(rolling_skewness([0.01, 0.02], 5)).all()
    assert rolling_skewness([0.01] * 4, 3)[-1] == 0.0
    with pytest.raises(ValueError):
        rolling_skewness([0.01, 0.02], 1)


def test_rolling_excess_kurtosis_matches_windowed_kurtosis():
    from quantbt.metrics import excess_kurtosis, rolling_excess_kurtosis

    r = np.array([0.01, -0.02, 0.03, -0.01, 0.02, -0.01, 0.04, -0.03])
    out = rolling_excess_kurtosis(r, 6)
    assert np.isnan(out[:5]).all()
    for i in range(5, len(r)):
        assert out[i] == pytest.approx(excess_kurtosis(r[i - 5 : i + 1]))


def test_rolling_excess_kurtosis_edge_cases():
    from quantbt.metrics import rolling_excess_kurtosis

    assert len(rolling_excess_kurtosis([], 3)) == 0
    assert np.isnan(rolling_excess_kurtosis([0.01, 0.02], 5)).all()
    assert rolling_excess_kurtosis([0.01] * 5, 4)[-1] == 0.0
    # windows shorter than 4 observations fall back to 0.0
    assert rolling_excess_kurtosis([0.01, 0.03, -0.02, 0.01], 3)[-1] == 0.0
    with pytest.raises(ValueError):
        rolling_excess_kurtosis([0.01, 0.02], 1)


def test_rolling_ulcer_index_matches_windowed_ulcer_index():
    from quantbt.metrics import rolling_ulcer_index, ulcer_index

    r = np.array([0.01, -0.02, 0.03, -0.01, 0.02, -0.01, 0.04, -0.03])
    out = rolling_ulcer_index(r, 4)
    assert np.isnan(out[:3]).all()
    for i in range(3, len(r)):
        assert out[i] == pytest.approx(ulcer_index(r[i - 3 : i + 1]))


def test_rolling_ulcer_index_ignores_drawdowns_outside_window():
    from quantbt.metrics import rolling_ulcer_index

    out = rolling_ulcer_index([-0.2, 0.01, 0.01, 0.01], 3)
    assert out[2] > 0.0
    assert out[3] == 0.0


def test_rolling_ulcer_index_edge_cases():
    from quantbt.metrics import rolling_ulcer_index

    assert len(rolling_ulcer_index([], 3)) == 0
    assert np.isnan(rolling_ulcer_index([0.01, 0.02], 5)).all()
    with pytest.raises(ValueError):
        rolling_ulcer_index([0.01, 0.02], 1)


def test_rolling_gain_to_pain_ratio_matches_windowed_ratio():
    from quantbt.metrics import gain_to_pain_ratio, rolling_gain_to_pain_ratio

    r = np.array([0.01, -0.02, 0.03, -0.01, 0.02, -0.01, 0.04, -0.03])
    out = rolling_gain_to_pain_ratio(r, 5)
    assert np.isnan(out[:4]).all()
    for i in range(4, len(r)):
        assert out[i] == pytest.approx(gain_to_pain_ratio(r[i - 4 : i + 1]))


def test_rolling_gain_to_pain_ratio_edge_cases():
    from quantbt.metrics import rolling_gain_to_pain_ratio

    assert len(rolling_gain_to_pain_ratio([], 3)) == 0
    assert np.isnan(rolling_gain_to_pain_ratio([0.01, 0.02], 5)).all()
    assert rolling_gain_to_pain_ratio([0.01] * 4, 2)[-1] == float("inf")
    assert rolling_gain_to_pain_ratio([0.0] * 4, 2)[-1] == 0.0
    with pytest.raises(ValueError):
        rolling_gain_to_pain_ratio([0.01, 0.02], 1)


def test_rolling_pain_index_matches_windowed_pain_index():
    from quantbt.metrics import pain_index, rolling_pain_index

    r = np.array([0.01, -0.02, 0.03, -0.01, 0.02, -0.01, 0.04, -0.03])
    out = rolling_pain_index(r, 4)
    assert np.isnan(out[:3]).all()
    for i in range(3, len(r)):
        assert out[i] == pytest.approx(pain_index(r[i - 3 : i + 1]))


def test_rolling_pain_index_ignores_drawdowns_outside_window():
    from quantbt.metrics import rolling_pain_index

    out = rolling_pain_index([-0.2, 0.01, 0.01, 0.01], 3)
    assert out[2] > 0.0
    assert out[3] == 0.0


def test_rolling_recovery_factor_matches_windowed_factor():
    from quantbt.metrics import recovery_factor, rolling_recovery_factor

    r = np.array([0.01, -0.02, 0.03, -0.01, 0.02, -0.01, 0.04, -0.03])
    out = rolling_recovery_factor(r, 5)
    assert np.isnan(out[:4]).all()
    for i in range(4, len(r)):
        assert out[i] == pytest.approx(recovery_factor(r[i - 4 : i + 1]))


def test_rolling_pain_and_recovery_edge_cases():
    from quantbt.metrics import rolling_pain_index, rolling_recovery_factor

    for fn in (rolling_pain_index, rolling_recovery_factor):
        assert len(fn([], 3)) == 0
        assert np.isnan(fn([0.01, 0.02], 5)).all()
        with pytest.raises(ValueError):
            fn([0.01, 0.02], 1)
    # a window with no drawdown yields 0.0 rather than NaN or inf
    assert rolling_recovery_factor([0.01, 0.01, 0.01], 3)[-1] == 0.0


def test_rolling_martin_and_pain_ratio_match_windowed_ratios():
    from quantbt.metrics import (
        martin_ratio,
        pain_ratio,
        rolling_martin_ratio,
        rolling_pain_ratio,
    )

    r = np.array([0.01, -0.02, 0.03, -0.01, 0.02, -0.01, 0.04, -0.03])
    for rolling, single in ((rolling_martin_ratio, martin_ratio), (rolling_pain_ratio, pain_ratio)):
        out = rolling(r, 4, periods_per_year=52)
        assert np.isnan(out[:3]).all()
        for i in range(3, len(r)):
            assert out[i] == pytest.approx(single(r[i - 3 : i + 1], 52))


def test_rolling_martin_and_pain_ratio_edge_cases():
    from quantbt.metrics import rolling_martin_ratio, rolling_pain_ratio

    for fn in (rolling_martin_ratio, rolling_pain_ratio):
        assert len(fn([], 3)) == 0
        assert np.isnan(fn([0.01, 0.02], 5)).all()
        with pytest.raises(ValueError):
            fn([0.01, 0.02], 1)
        # a window with no drawdown yields 0.0 rather than NaN or inf
        assert fn([0.01, 0.01, 0.01], 3)[-1] == 0.0


def test_rolling_burke_ratio_matches_windowed_ratio():
    from quantbt.metrics import burke_ratio, rolling_burke_ratio

    r = np.array([0.01, -0.02, 0.03, -0.01, 0.02, -0.01, 0.04, -0.03])
    out = rolling_burke_ratio(r, 4, periods_per_year=52)
    assert np.isnan(out[:3]).all()
    for i in range(3, len(r)):
        assert out[i] == pytest.approx(burke_ratio(r[i - 3 : i + 1], 52))


def test_rolling_burke_ratio_edge_cases():
    from quantbt.metrics import rolling_burke_ratio

    assert len(rolling_burke_ratio([], 3)) == 0
    assert np.isnan(rolling_burke_ratio([0.01, 0.02], 5)).all()
    with pytest.raises(ValueError):
        rolling_burke_ratio([0.01, 0.02], 1)
    # a window with no drawdown yields 0.0 rather than NaN or inf
    assert rolling_burke_ratio([0.01, 0.01, 0.01], 3)[-1] == 0.0


def test_rolling_payoff_ratio_matches_windowed_ratio():
    from quantbt.metrics import payoff_ratio, rolling_payoff_ratio

    r = np.array([0.01, -0.02, 0.03, -0.01, 0.02, -0.01, 0.04, -0.03])
    out = rolling_payoff_ratio(r, 4)
    assert np.isnan(out[:3]).all()
    for i in range(3, len(r)):
        assert out[i] == pytest.approx(payoff_ratio(r[i - 3 : i + 1]))


def test_rolling_payoff_ratio_edge_cases():
    from quantbt.metrics import rolling_payoff_ratio

    assert len(rolling_payoff_ratio([], 3)) == 0
    assert np.isnan(rolling_payoff_ratio([0.01, 0.02], 5)).all()
    with pytest.raises(ValueError):
        rolling_payoff_ratio([0.01, 0.02], 1)
    # wins without losses are inf, losses without wins are 0.0
    assert rolling_payoff_ratio([0.01, 0.02, 0.03], 3)[-1] == float("inf")
    assert rolling_payoff_ratio([-0.01, -0.02, -0.03], 3)[-1] == 0.0


def test_rolling_kelly_fraction_matches_windowed_fraction():
    from quantbt.metrics import kelly_fraction, rolling_kelly_fraction

    r = np.array([0.01, -0.02, 0.03, -0.01, 0.02, -0.01, 0.04, -0.03])
    out = rolling_kelly_fraction(r, 5)
    assert np.isnan(out[:4]).all()
    for i in range(4, len(r)):
        assert out[i] == pytest.approx(kelly_fraction(r[i - 4 : i + 1]))


def test_rolling_kelly_fraction_edge_cases():
    from quantbt.metrics import rolling_kelly_fraction

    assert len(rolling_kelly_fraction([], 3)) == 0
    assert np.isnan(rolling_kelly_fraction([0.01, 0.02], 5)).all()
    with pytest.raises(ValueError):
        rolling_kelly_fraction([0.01, 0.02], 1)
    # all wins -> 1.0, all losses or flat -> 0.0, and a losing edge goes negative
    assert rolling_kelly_fraction([0.01, 0.02, 0.03], 3)[-1] == 1.0
    assert rolling_kelly_fraction([-0.01, -0.02, -0.03], 3)[-1] == 0.0
    assert rolling_kelly_fraction([0.0, 0.0, 0.0], 3)[-1] == 0.0
    assert rolling_kelly_fraction([0.01, -0.03, -0.03, 0.01], 4)[-1] < 0


def test_rolling_max_drawdown_duration_matches_windowed_duration():
    from quantbt.metrics import max_drawdown_duration, rolling_max_drawdown_duration

    r = np.array([0.1, -0.05, 0.01, 0.01, 0.1, -0.01, -0.02, 0.03])
    out = rolling_max_drawdown_duration(r, 4)
    assert np.isnan(out[:3]).all()
    for i in range(3, len(r)):
        assert out[i] == max_drawdown_duration(r[i - 3 : i + 1])


def test_rolling_max_drawdown_duration_edge_cases():
    from quantbt.metrics import rolling_max_drawdown_duration

    assert len(rolling_max_drawdown_duration([], 3)) == 0
    assert np.isnan(rolling_max_drawdown_duration([0.01, 0.02], 5)).all()
    with pytest.raises(ValueError):
        rolling_max_drawdown_duration([0.01, 0.02], 1)
    # steady gains never draw down; a steady slide spends the whole window underwater
    assert rolling_max_drawdown_duration([0.01, 0.02, 0.03], 3)[-1] == 0
    assert rolling_max_drawdown_duration([-0.01, -0.02, -0.03], 3)[-1] == 3


def test_rolling_annualized_return_matches_windowed_cagr():
    from quantbt.metrics import annualized_return, rolling_annualized_return

    r = np.array([0.01, -0.02, 0.03, 0.005, -0.01, 0.02])
    out = rolling_annualized_return(r, 3, periods_per_year=12)
    assert np.isnan(out[:2]).all()
    for i in range(2, len(r)):
        assert out[i] == pytest.approx(annualized_return(r[i - 2 : i + 1], 12))


def test_rolling_annualized_return_edge_cases():
    from quantbt.metrics import rolling_annualized_return

    assert len(rolling_annualized_return([], 3)) == 0
    assert np.isnan(rolling_annualized_return([0.01, 0.02], 5)).all()
    with pytest.raises(ValueError):
        rolling_annualized_return([0.01, 0.02], 1)
    # a total wipe-out inside the window is a -100% annual return
    assert rolling_annualized_return([0.01, -1.0, 0.02], 3)[-1] == -1.0


def test_downside_deviation_is_rms_of_shortfalls():
    from quantbt.metrics import downside_deviation

    r = np.array([0.01, -0.02, 0.03, -0.01, 0.005])
    dd = downside_deviation(r, periods_per_year=12)
    assert dd == pytest.approx(np.sqrt((0.02**2 + 0.01**2) / 5) * np.sqrt(12))
    # a higher target counts more returns as downside
    assert downside_deviation(r, 12, target=0.02) > dd


def test_downside_deviation_edge_cases():
    from quantbt.metrics import downside_deviation

    assert downside_deviation([]) == 0.0
    assert downside_deviation([0.01, 0.02, 0.03]) == 0.0


def test_rolling_downside_deviation_matches_windowed_value():
    from quantbt.metrics import downside_deviation, rolling_downside_deviation

    r = np.array([0.01, -0.02, 0.03, -0.01, 0.005, -0.015])
    out = rolling_downside_deviation(r, 3, periods_per_year=12)
    assert np.isnan(out[:2]).all()
    for i in range(2, len(r)):
        assert out[i] == pytest.approx(downside_deviation(r[i - 2 : i + 1], 12))


def test_rolling_downside_deviation_edge_cases():
    from quantbt.metrics import rolling_downside_deviation

    assert len(rolling_downside_deviation([], 3)) == 0
    assert np.isnan(rolling_downside_deviation([0.01, 0.02], 5)).all()
    with pytest.raises(ValueError):
        rolling_downside_deviation([0.01, 0.02], 1)
    assert rolling_downside_deviation([0.01, 0.02, 0.03], 3)[-1] == 0.0


def test_max_losing_streak_counts_longest_run():
    from quantbt.metrics import max_losing_streak

    r = [0.01, -0.01, -0.02, -0.03, 0.02, -0.01, 0.0, -0.02, -0.02]
    assert max_losing_streak(r) == 3
    # a flat period breaks the streak
    assert max_losing_streak([-0.01, 0.0, -0.01]) == 1


def test_max_losing_streak_edge_cases():
    from quantbt.metrics import max_losing_streak

    assert max_losing_streak([]) == 0
    assert max_losing_streak([0.01, 0.02]) == 0
    assert max_losing_streak([-0.01, -0.02, -0.03]) == 3


def test_rolling_max_losing_streak_matches_windowed_value():
    from quantbt.metrics import max_losing_streak, rolling_max_losing_streak

    r = np.array([0.01, -0.02, -0.03, 0.01, -0.01, -0.02, -0.01])
    out = rolling_max_losing_streak(r, 4)
    assert np.isnan(out[:3]).all()
    for i in range(3, len(r)):
        assert out[i] == max_losing_streak(r[i - 3 : i + 1])
    assert out[-1] == 3


def test_rolling_max_losing_streak_edge_cases():
    from quantbt.metrics import rolling_max_losing_streak

    assert len(rolling_max_losing_streak([], 3)) == 0
    assert np.isnan(rolling_max_losing_streak([0.01, 0.02], 5)).all()
    with pytest.raises(ValueError):
        rolling_max_losing_streak([-0.01, -0.02], 1)
