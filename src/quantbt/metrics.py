"""Performance and risk metrics on a series of periodic returns."""
from __future__ import annotations

import numpy as np


def sharpe_ratio(returns, periods_per_year: int = 252, risk_free: float = 0.0) -> float:
    r = np.asarray(returns, dtype=float) - risk_free / periods_per_year
    sd = r.std(ddof=1)
    if len(r) < 2 or sd < 1e-12:
        return 0.0
    return float(r.mean() / sd * np.sqrt(periods_per_year))


def max_drawdown(returns) -> float:
    equity = np.cumprod(1.0 + np.asarray(returns, dtype=float))
    peak = np.maximum.accumulate(equity)
    return float(((equity - peak) / peak).min()) if len(equity) else 0.0


def sortino_ratio(
    returns,
    periods_per_year: int = 252,
    risk_free: float = 0.0,
    target: float = 0.0,
) -> float:
    """Annualised Sortino ratio: excess return over downside deviation.

    Downside deviation is the root-mean-square of returns below ``target``
    (measured per period). Returns 0.0 when there is no downside or fewer
    than two observations.
    """
    r = np.asarray(returns, dtype=float)
    if len(r) < 2:
        return 0.0
    excess = r - risk_free / periods_per_year
    downside = np.minimum(r - target, 0.0)
    dd = np.sqrt(np.mean(downside**2))
    if dd < 1e-12:
        return 0.0
    return float(excess.mean() / dd * np.sqrt(periods_per_year))


def downside_deviation(returns, periods_per_year: int = 252, target: float = 0.0) -> float:
    """Annualised downside deviation: root-mean-square of returns below ``target``.

    This is the same denominator :func:`sortino_ratio` uses, scaled by
    ``sqrt(periods_per_year)``. Returns 0.0 for an empty series or one with no
    returns below ``target``.
    """
    r = np.asarray(returns, dtype=float)
    if len(r) == 0:
        return 0.0
    downside = np.minimum(r - target, 0.0)
    return float(np.sqrt(np.mean(downside**2)) * np.sqrt(periods_per_year))


def max_losing_streak(returns) -> int:
    """Longest run of consecutive periods with a strictly negative return.

    A zero or positive return ends the streak. Returns 0 for an empty series
    or one without losses.
    """
    r = np.asarray(returns, dtype=float)
    longest = current = 0
    for x in r:
        current = current + 1 if x < 0 else 0
        longest = max(longest, current)
    return longest


def value_at_risk(returns, confidence: float = 0.95) -> float:
    """Historical VaR, reported as a positive loss fraction.

    The loss that is exceeded in only ``1 - confidence`` of periods.
    Returns 0.0 for empty input or if the quantile is a gain.
    """
    if not 0.0 < confidence < 1.0:
        raise ValueError("confidence must be in (0, 1)")
    r = np.asarray(returns, dtype=float)
    if len(r) == 0:
        return 0.0
    return float(max(-np.quantile(r, 1.0 - confidence), 0.0))


def cvar(returns, confidence: float = 0.95) -> float:
    """Historical CVaR (expected shortfall) as a positive loss fraction.

    Mean loss over the periods at or beyond the VaR threshold.
    """
    if not 0.0 < confidence < 1.0:
        raise ValueError("confidence must be in (0, 1)")
    r = np.asarray(returns, dtype=float)
    if len(r) == 0:
        return 0.0
    cutoff = np.quantile(r, 1.0 - confidence)
    return float(max(-r[r <= cutoff].mean(), 0.0))


def annualized_return(returns, periods_per_year: int = 252) -> float:
    """Compound annual growth rate implied by periodic returns."""
    r = np.asarray(returns, dtype=float)
    if len(r) == 0:
        return 0.0
    growth = float(np.prod(1.0 + r))
    if growth <= 0:
        return -1.0
    return growth ** (periods_per_year / len(r)) - 1.0


def annualized_volatility(returns, periods_per_year: int = 252) -> float:
    """Annualised sample standard deviation of returns."""
    r = np.asarray(returns, dtype=float)
    if len(r) < 2:
        return 0.0
    return float(r.std(ddof=1) * np.sqrt(periods_per_year))


def calmar_ratio(returns, periods_per_year: int = 252) -> float:
    """Annualised return divided by the absolute max drawdown (0.0 if no drawdown)."""
    dd = abs(max_drawdown(returns))
    if dd < 1e-12:
        return 0.0
    return annualized_return(returns, periods_per_year) / dd


def max_drawdown_duration(returns) -> int:
    """Longest stretch, in periods, spent below a previous equity peak."""
    r = np.asarray(returns, dtype=float)
    if len(r) == 0:
        return 0
    equity = np.concatenate([[1.0], np.cumprod(1.0 + r)])  # start from initial capital
    peak = np.maximum.accumulate(equity)
    longest = current = 0
    for under in equity[1:] < peak[1:]:
        current = current + 1 if under else 0
        longest = max(longest, current)
    return longest


def profit_factor(returns) -> float:
    """Gross gains divided by gross losses.

    Returns ``inf`` when there are gains but no losses and 0.0 when there
    are neither.
    """
    r = np.asarray(returns, dtype=float)
    gains = r[r > 0].sum()
    losses = -r[r < 0].sum()
    if losses == 0:
        return float("inf") if gains > 0 else 0.0
    return float(gains / losses)


def skewness(returns) -> float:
    """Sample skewness (Fisher-Pearson, population moments); 0.0 if undefined."""
    r = np.asarray(returns, dtype=float)
    if len(r) < 3:
        return 0.0
    sd = r.std()
    if sd < 1e-12:
        return 0.0
    return float(np.mean(((r - r.mean()) / sd) ** 3))


def excess_kurtosis(returns) -> float:
    """Excess kurtosis (0 for a normal distribution); 0.0 if undefined."""
    r = np.asarray(returns, dtype=float)
    if len(r) < 4:
        return 0.0
    sd = r.std()
    if sd < 1e-12:
        return 0.0
    return float(np.mean(((r - r.mean()) / sd) ** 4) - 3.0)


def tail_ratio(returns, percentile: float = 95.0) -> float:
    """Size of the right tail relative to the left tail.

    ``|P_percentile| / |P_(100-percentile)|`` of the returns. Returns 0.0 for
    empty input or when the left tail is zero.
    """
    if not 50.0 < percentile < 100.0:
        raise ValueError("percentile must be in (50, 100)")
    r = np.asarray(returns, dtype=float)
    if len(r) == 0:
        return 0.0
    left = abs(np.percentile(r, 100.0 - percentile))
    if left < 1e-12:
        return 0.0
    return float(abs(np.percentile(r, percentile)) / left)


def payoff_ratio(returns) -> float:
    """Average winning return divided by the average losing return (absolute).

    Returns ``inf`` when there are wins but no losses and 0.0 when there are
    no wins.
    """
    r = np.asarray(returns, dtype=float)
    wins, losses = r[r > 0], r[r < 0]
    if len(wins) == 0:
        return 0.0
    if len(losses) == 0:
        return float("inf")
    return float(wins.mean() / -losses.mean())


def kelly_fraction(returns) -> float:
    """Kelly-optimal fraction of capital to risk, ``W - (1 - W) / R``.

    ``W`` is the win rate among non-zero returns and ``R`` the payoff ratio.
    The result can be negative (no edge); it is not clipped. Returns 0.0
    when there are no wins or no losses to estimate it from.
    """
    r = np.asarray(returns, dtype=float)
    active = r[r != 0]
    if len(active) == 0 or not (active > 0).any():
        return 0.0
    if not (active < 0).any():
        return 1.0
    w = float((active > 0).mean())
    return w - (1.0 - w) / payoff_ratio(active)


def win_rate(returns) -> float:
    """Fraction of periods with a strictly positive return (0.0 for empty input)."""
    r = np.asarray(returns, dtype=float)
    if len(r) == 0:
        return 0.0
    return float((r > 0).mean())


def omega_ratio(returns, threshold: float = 0.0) -> float:
    """Omega ratio: gains above ``threshold`` divided by shortfalls below it.

    Returns ``inf`` when there are gains but no shortfall and 0.0 when there
    are neither (or the input is empty).
    """
    r = np.asarray(returns, dtype=float)
    if len(r) == 0:
        return 0.0
    gains = np.maximum(r - threshold, 0.0).sum()
    shortfall = np.maximum(threshold - r, 0.0).sum()
    if shortfall == 0:
        return float("inf") if gains > 0 else 0.0
    return float(gains / shortfall)


def ulcer_index(returns) -> float:
    """Ulcer index: root-mean-square of percentage drawdowns (as a fraction).

    Penalises both the depth and the duration of drawdowns. Returns 0.0 for
    empty input.
    """
    r = np.asarray(returns, dtype=float)
    if len(r) == 0:
        return 0.0
    equity = np.concatenate([[1.0], np.cumprod(1.0 + r)])
    drawdown = equity / np.maximum.accumulate(equity) - 1.0
    return float(np.sqrt(np.mean(drawdown**2)))


def gain_to_pain_ratio(returns) -> float:
    """Sum of all returns divided by the absolute sum of the negative returns.

    Returns ``inf`` when the total is positive and there are no losses, and
    0.0 for empty input or when nothing is gained or lost.
    """
    r = np.asarray(returns, dtype=float)
    pain = -r[r < 0].sum()
    total = r.sum()
    if pain == 0:
        return float("inf") if total > 0 else 0.0
    return float(total / pain)


def pain_index(returns) -> float:
    """Mean absolute drawdown (as a fraction); 0.0 for empty input.

    A gentler cousin of the ulcer index: drawdowns are averaged rather than
    squared, so a single deep drawdown is penalised less.
    """
    r = np.asarray(returns, dtype=float)
    if len(r) == 0:
        return 0.0
    equity = np.concatenate([[1.0], np.cumprod(1.0 + r)])
    drawdown = equity / np.maximum.accumulate(equity) - 1.0
    return float(np.mean(-drawdown))


def recovery_factor(returns) -> float:
    """Total compounded return divided by the absolute max drawdown.

    Returns 0.0 when there is no drawdown.
    """
    r = np.asarray(returns, dtype=float)
    dd = abs(max_drawdown(r))
    if len(r) == 0 or dd < 1e-12:
        return 0.0
    return float((np.prod(1.0 + r) - 1.0) / dd)


def martin_ratio(returns, periods_per_year: int = 252) -> float:
    """Annualised return divided by the ulcer index (0.0 if there is no drawdown)."""
    ui = ulcer_index(returns)
    if ui < 1e-12:
        return 0.0
    return annualized_return(returns, periods_per_year) / ui


def pain_ratio(returns, periods_per_year: int = 252) -> float:
    """Annualised return divided by the pain index (0.0 if there is no drawdown)."""
    pi = pain_index(returns)
    if pi < 1e-12:
        return 0.0
    return annualized_return(returns, periods_per_year) / pi


def burke_ratio(returns, periods_per_year: int = 252) -> float:
    """Annualised return divided by the root of the summed squared drawdowns.

    Each drawdown episode (from a peak until the equity curve regains it)
    contributes its deepest point. Returns 0.0 when there is no drawdown.
    """
    r = np.asarray(returns, dtype=float)
    if len(r) == 0:
        return 0.0
    equity = np.concatenate([[1.0], np.cumprod(1.0 + r)])
    drawdown = equity / np.maximum.accumulate(equity) - 1.0
    episodes = []
    trough = 0.0
    for d in drawdown:
        if d < 0.0:
            trough = min(trough, d)
        elif trough < 0.0:
            episodes.append(trough)
            trough = 0.0
    if trough < 0.0:
        episodes.append(trough)
    if not episodes:
        return 0.0
    return annualized_return(r, periods_per_year) / float(np.sqrt(np.sum(np.square(episodes))))


def _paired(returns, benchmark) -> tuple[np.ndarray, np.ndarray]:
    r = np.asarray(returns, dtype=float)
    b = np.asarray(benchmark, dtype=float)
    if r.shape != b.shape:
        raise ValueError("returns and benchmark must have the same length")
    return r, b


def beta(returns, benchmark) -> float:
    """Sensitivity of ``returns`` to ``benchmark`` (cov / benchmark variance).

    Returns 0.0 for fewer than two observations or a constant benchmark.
    """
    r, b = _paired(returns, benchmark)
    if len(r) < 2:
        return 0.0
    var = b.var(ddof=1)
    if var < 1e-18:
        return 0.0
    return float(np.cov(r, b, ddof=1)[0, 1] / var)


def alpha(returns, benchmark, periods_per_year: int = 252, risk_free: float = 0.0) -> float:
    """Annualised Jensen's alpha versus ``benchmark``."""
    r, b = _paired(returns, benchmark)
    if len(r) < 2:
        return 0.0
    rf = risk_free / periods_per_year
    bt = beta(r, b)
    return float(((r - rf).mean() - bt * (b - rf).mean()) * periods_per_year)


def information_ratio(returns, benchmark, periods_per_year: int = 252) -> float:
    """Annualised active return over tracking error (0.0 if tracking error is ~0)."""
    r, b = _paired(returns, benchmark)
    if len(r) < 2:
        return 0.0
    active = r - b
    sd = active.std(ddof=1)
    if sd < 1e-12:
        return 0.0
    return float(active.mean() / sd * np.sqrt(periods_per_year))


def _capture(returns, benchmark, mask_fn) -> float:
    r, b = _paired(returns, benchmark)
    sel = mask_fn(b)
    if not sel.any():
        return 0.0
    # Geometric mean return in the selected periods, strategy over benchmark.
    rs = np.prod(1.0 + r[sel]) ** (1.0 / sel.sum()) - 1.0
    bs = np.prod(1.0 + b[sel]) ** (1.0 / sel.sum()) - 1.0
    if abs(bs) < 1e-12:
        return 0.0
    return float(rs / bs)


def up_capture(returns, benchmark) -> float:
    """Share of the benchmark's gains captured in periods when it rose.

    Ratio of the strategy's to the benchmark's geometric mean return over
    periods with a positive benchmark return. Above 1 means the strategy
    gained more than the benchmark in up markets. Returns 0.0 if the
    benchmark never rose.
    """
    return _capture(returns, benchmark, lambda b: b > 0)


def down_capture(returns, benchmark) -> float:
    """Share of the benchmark's losses suffered in periods when it fell.

    Like :func:`up_capture` over periods with a negative benchmark return.
    Below 1 means the strategy lost less than the benchmark in down
    markets. Returns 0.0 if the benchmark never fell.
    """
    return _capture(returns, benchmark, lambda b: b < 0)


def _check_window(returns, window: int) -> np.ndarray:
    if window < 2:
        raise ValueError("window must be at least 2")
    return np.asarray(returns, dtype=float)


def rolling_volatility(returns, window: int, periods_per_year: int = 252) -> np.ndarray:
    """Annualised sample std over a trailing ``window``.

    The result has the same length as ``returns``; the first ``window - 1``
    entries are NaN because the window is not yet full.
    """
    r = _check_window(returns, window)
    out = np.full(len(r), np.nan)
    for i in range(window - 1, len(r)):
        out[i] = r[i - window + 1 : i + 1].std(ddof=1) * np.sqrt(periods_per_year)
    return out


def rolling_sharpe(
    returns, window: int, periods_per_year: int = 252, risk_free: float = 0.0
) -> np.ndarray:
    """Sharpe ratio over a trailing ``window`` (NaN until the window is full).

    Windows with ~zero volatility yield 0.0, matching :func:`sharpe_ratio`.
    """
    r = _check_window(returns, window)
    out = np.full(len(r), np.nan)
    for i in range(window - 1, len(r)):
        out[i] = sharpe_ratio(r[i - window + 1 : i + 1], periods_per_year, risk_free)
    return out


def rolling_max_drawdown(returns, window: int) -> np.ndarray:
    """Worst peak-to-trough drawdown inside a trailing ``window`` of returns.

    Each window is measured on its own, starting from an equity of 1.0, so the
    result is the same as :func:`max_drawdown` applied to that slice (NaN until
    the window is full). Values are <= 0.
    """
    r = _check_window(returns, window)
    out = np.full(len(r), np.nan)
    for i in range(window - 1, len(r)):
        out[i] = max_drawdown(r[i - window + 1 : i + 1])
    return out


def rolling_sortino(
    returns,
    window: int,
    periods_per_year: int = 252,
    risk_free: float = 0.0,
    target: float = 0.0,
) -> np.ndarray:
    """Sortino ratio over a trailing ``window`` (NaN until the window is full).

    Windows with no downside yield 0.0, matching :func:`sortino_ratio`.
    """
    r = _check_window(returns, window)
    out = np.full(len(r), np.nan)
    for i in range(window - 1, len(r)):
        out[i] = sortino_ratio(
            r[i - window + 1 : i + 1], periods_per_year, risk_free, target
        )
    return out


def rolling_calmar(returns, window: int, periods_per_year: int = 252) -> np.ndarray:
    """Calmar ratio over a trailing ``window`` (NaN until the window is full).

    Windows with no drawdown yield 0.0, matching :func:`calmar_ratio`.
    """
    r = _check_window(returns, window)
    out = np.full(len(r), np.nan)
    for i in range(window - 1, len(r)):
        out[i] = calmar_ratio(r[i - window + 1 : i + 1], periods_per_year)
    return out


def rolling_value_at_risk(
    returns, window: int, confidence: float = 0.95
) -> np.ndarray:
    """Historical VaR over a trailing ``window`` (NaN until the window is full).

    Each window is evaluated with :func:`value_at_risk`, so losses are reported
    as positive fractions.
    """
    if not 0.0 < confidence < 1.0:
        raise ValueError("confidence must be in (0, 1)")
    r = _check_window(returns, window)
    out = np.full(len(r), np.nan)
    for i in range(window - 1, len(r)):
        out[i] = value_at_risk(r[i - window + 1 : i + 1], confidence)
    return out


def rolling_cvar(returns, window: int, confidence: float = 0.95) -> np.ndarray:
    """Historical CVaR over a trailing ``window`` (NaN until the window is full).

    Each window is evaluated with :func:`cvar`, so losses are reported as
    positive fractions.
    """
    if not 0.0 < confidence < 1.0:
        raise ValueError("confidence must be in (0, 1)")
    r = _check_window(returns, window)
    out = np.full(len(r), np.nan)
    for i in range(window - 1, len(r)):
        out[i] = cvar(r[i - window + 1 : i + 1], confidence)
    return out


def rolling_beta(returns, benchmark, window: int) -> np.ndarray:
    """Beta versus ``benchmark`` over a trailing ``window`` (NaN until full).

    Each window is evaluated with :func:`beta`, so constant-benchmark windows
    yield 0.0.
    """
    r, b = _paired(returns, benchmark)
    _check_window(r, window)
    out = np.full(len(r), np.nan)
    for i in range(window - 1, len(r)):
        out[i] = beta(r[i - window + 1 : i + 1], b[i - window + 1 : i + 1])
    return out


def rolling_alpha(
    returns,
    benchmark,
    window: int,
    periods_per_year: int = 252,
    risk_free: float = 0.0,
) -> np.ndarray:
    """Annualised Jensen's alpha over a trailing ``window`` (NaN until full).

    Each window is evaluated with :func:`alpha`.
    """
    r, b = _paired(returns, benchmark)
    _check_window(r, window)
    out = np.full(len(r), np.nan)
    for i in range(window - 1, len(r)):
        out[i] = alpha(
            r[i - window + 1 : i + 1],
            b[i - window + 1 : i + 1],
            periods_per_year,
            risk_free,
        )
    return out


def rolling_information_ratio(
    returns,
    benchmark,
    window: int,
    periods_per_year: int = 252,
) -> np.ndarray:
    """Annualised information ratio over a trailing ``window`` (NaN until full).

    Each window is evaluated with :func:`information_ratio`, so windows with
    (near) zero tracking error yield 0.0.
    """
    r, b = _paired(returns, benchmark)
    _check_window(r, window)
    out = np.full(len(r), np.nan)
    for i in range(window - 1, len(r)):
        out[i] = information_ratio(
            r[i - window + 1 : i + 1],
            b[i - window + 1 : i + 1],
            periods_per_year,
        )
    return out


def _rolling_capture(returns, benchmark, window: int, capture_fn) -> np.ndarray:
    r, b = _paired(returns, benchmark)
    _check_window(r, window)
    out = np.full(len(r), np.nan)
    for i in range(window - 1, len(r)):
        out[i] = capture_fn(r[i - window + 1 : i + 1], b[i - window + 1 : i + 1])
    return out


def rolling_up_capture(returns, benchmark, window: int) -> np.ndarray:
    """:func:`up_capture` over a trailing ``window`` (NaN until full).

    Windows in which the benchmark never rose yield 0.0.
    """
    return _rolling_capture(returns, benchmark, window, up_capture)


def rolling_down_capture(returns, benchmark, window: int) -> np.ndarray:
    """:func:`down_capture` over a trailing ``window`` (NaN until full).

    Windows in which the benchmark never fell yield 0.0.
    """
    return _rolling_capture(returns, benchmark, window, down_capture)


def rolling_win_rate(returns, window: int) -> np.ndarray:
    """Fraction of strictly positive returns over a trailing ``window``.

    The result is NaN until the window is full.
    """
    r = _check_window(returns, window)
    out = np.full(len(r), np.nan)
    for i in range(window - 1, len(r)):
        out[i] = win_rate(r[i - window + 1 : i + 1])
    return out


def rolling_omega_ratio(returns, window: int, threshold: float = 0.0) -> np.ndarray:
    """Omega ratio over a trailing ``window`` (NaN until the window is full).

    Each window is evaluated with :func:`omega_ratio`.
    """
    r = _check_window(returns, window)
    out = np.full(len(r), np.nan)
    for i in range(window - 1, len(r)):
        out[i] = omega_ratio(r[i - window + 1 : i + 1], threshold)
    return out


def rolling_tail_ratio(returns, window: int, percentile: float = 95.0) -> np.ndarray:
    """Tail ratio over a trailing ``window`` (NaN until the window is full).

    Each window is evaluated with :func:`tail_ratio`.
    """
    if not 50.0 < percentile < 100.0:
        raise ValueError("percentile must be in (50, 100)")
    r = _check_window(returns, window)
    out = np.full(len(r), np.nan)
    for i in range(window - 1, len(r)):
        out[i] = tail_ratio(r[i - window + 1 : i + 1], percentile)
    return out


def rolling_profit_factor(returns, window: int) -> np.ndarray:
    """Profit factor over a trailing ``window`` (NaN until the window is full).

    Each window is evaluated with :func:`profit_factor`.
    """
    r = _check_window(returns, window)
    out = np.full(len(r), np.nan)
    for i in range(window - 1, len(r)):
        out[i] = profit_factor(r[i - window + 1 : i + 1])
    return out


def rolling_skewness(returns, window: int) -> np.ndarray:
    """Skewness over a trailing ``window`` (NaN until the window is full).

    Each window is evaluated with :func:`skewness`.
    """
    r = _check_window(returns, window)
    out = np.full(len(r), np.nan)
    for i in range(window - 1, len(r)):
        out[i] = skewness(r[i - window + 1 : i + 1])
    return out


def rolling_excess_kurtosis(returns, window: int) -> np.ndarray:
    """Excess kurtosis over a trailing ``window`` (NaN until the window is full).

    Each window is evaluated with :func:`excess_kurtosis`.
    """
    r = _check_window(returns, window)
    out = np.full(len(r), np.nan)
    for i in range(window - 1, len(r)):
        out[i] = excess_kurtosis(r[i - window + 1 : i + 1])
    return out


def rolling_ulcer_index(returns, window: int) -> np.ndarray:
    """Ulcer index over a trailing ``window`` (NaN until the window is full).

    Each window is evaluated with :func:`ulcer_index`, so drawdowns are
    measured from the peak inside that window only.
    """
    r = _check_window(returns, window)
    out = np.full(len(r), np.nan)
    for i in range(window - 1, len(r)):
        out[i] = ulcer_index(r[i - window + 1 : i + 1])
    return out


def rolling_gain_to_pain_ratio(returns, window: int) -> np.ndarray:
    """Gain-to-pain ratio over a trailing ``window`` (NaN until the window is full).

    Each window is evaluated with :func:`gain_to_pain_ratio`.
    """
    r = _check_window(returns, window)
    out = np.full(len(r), np.nan)
    for i in range(window - 1, len(r)):
        out[i] = gain_to_pain_ratio(r[i - window + 1 : i + 1])
    return out


def rolling_pain_index(returns, window: int) -> np.ndarray:
    """Pain index over a trailing ``window`` (NaN until the window is full).

    Each window is evaluated with :func:`pain_index`.
    """
    r = _check_window(returns, window)
    out = np.full(len(r), np.nan)
    for i in range(window - 1, len(r)):
        out[i] = pain_index(r[i - window + 1 : i + 1])
    return out


def rolling_recovery_factor(returns, window: int) -> np.ndarray:
    """Recovery factor over a trailing ``window`` (NaN until the window is full).

    Each window is evaluated with :func:`recovery_factor`.
    """
    r = _check_window(returns, window)
    out = np.full(len(r), np.nan)
    for i in range(window - 1, len(r)):
        out[i] = recovery_factor(r[i - window + 1 : i + 1])
    return out


def rolling_martin_ratio(returns, window: int, periods_per_year: int = 252) -> np.ndarray:
    """Martin ratio over a trailing ``window`` (NaN until the window is full).

    Each window is evaluated with :func:`martin_ratio`.
    """
    r = _check_window(returns, window)
    out = np.full(len(r), np.nan)
    for i in range(window - 1, len(r)):
        out[i] = martin_ratio(r[i - window + 1 : i + 1], periods_per_year)
    return out


def rolling_pain_ratio(returns, window: int, periods_per_year: int = 252) -> np.ndarray:
    """Pain ratio over a trailing ``window`` (NaN until the window is full).

    Each window is evaluated with :func:`pain_ratio`.
    """
    r = _check_window(returns, window)
    out = np.full(len(r), np.nan)
    for i in range(window - 1, len(r)):
        out[i] = pain_ratio(r[i - window + 1 : i + 1], periods_per_year)
    return out


def rolling_burke_ratio(returns, window: int, periods_per_year: int = 252) -> np.ndarray:
    """Burke ratio over a trailing ``window`` (NaN until the window is full).

    Each window is evaluated with :func:`burke_ratio`.
    """
    r = _check_window(returns, window)
    out = np.full(len(r), np.nan)
    for i in range(window - 1, len(r)):
        out[i] = burke_ratio(r[i - window + 1 : i + 1], periods_per_year)
    return out


def rolling_payoff_ratio(returns, window: int) -> np.ndarray:
    """Payoff ratio over a trailing ``window`` (NaN until the window is full).

    Each window is evaluated with :func:`payoff_ratio`, so a window with wins
    but no losses is ``inf`` and one with no wins is 0.0.
    """
    r = _check_window(returns, window)
    out = np.full(len(r), np.nan)
    for i in range(window - 1, len(r)):
        out[i] = payoff_ratio(r[i - window + 1 : i + 1])
    return out


def rolling_kelly_fraction(returns, window: int) -> np.ndarray:
    """Kelly fraction over a trailing ``window`` (NaN until the window is full).

    Each window is evaluated with :func:`kelly_fraction`, so values are not
    clipped and can be negative when a window shows no edge.
    """
    r = _check_window(returns, window)
    out = np.full(len(r), np.nan)
    for i in range(window - 1, len(r)):
        out[i] = kelly_fraction(r[i - window + 1 : i + 1])
    return out


def rolling_max_drawdown_duration(returns, window: int) -> np.ndarray:
    """Longest drawdown, in periods, over a trailing ``window`` (NaN until the window is full).

    Each window is evaluated with :func:`max_drawdown_duration`, so peaks are
    taken from inside that window only and values never exceed ``window``.
    """
    r = _check_window(returns, window)
    out = np.full(len(r), np.nan)
    for i in range(window - 1, len(r)):
        out[i] = max_drawdown_duration(r[i - window + 1 : i + 1])
    return out


def rolling_annualized_return(returns, window: int, periods_per_year: int = 252) -> np.ndarray:
    """Compound annual growth rate over a trailing ``window`` (NaN until the window is full).

    Each window is evaluated with :func:`annualized_return`, so a window that
    loses everything is -1.0.
    """
    r = _check_window(returns, window)
    out = np.full(len(r), np.nan)
    for i in range(window - 1, len(r)):
        out[i] = annualized_return(r[i - window + 1 : i + 1], periods_per_year)
    return out


def rolling_downside_deviation(
    returns, window: int, periods_per_year: int = 252, target: float = 0.0
) -> np.ndarray:
    """Annualised downside deviation over a trailing ``window`` (NaN until the window is full).

    Each window is evaluated with :func:`downside_deviation`, so windows with no
    returns below ``target`` yield 0.0.
    """
    r = _check_window(returns, window)
    out = np.full(len(r), np.nan)
    for i in range(window - 1, len(r)):
        out[i] = downside_deviation(r[i - window + 1 : i + 1], periods_per_year, target)
    return out


def rolling_max_losing_streak(returns, window: int) -> np.ndarray:
    """Longest losing streak over a trailing ``window`` (NaN until the window is full).

    Each window is evaluated with :func:`max_losing_streak`, so streaks are
    counted from inside that window only and never exceed ``window``.
    """
    r = _check_window(returns, window)
    out = np.full(len(r), np.nan)
    for i in range(window - 1, len(r)):
        out[i] = max_losing_streak(r[i - window + 1 : i + 1])
    return out
