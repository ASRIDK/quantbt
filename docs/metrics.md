# Metrics

All functions in `quantbt.metrics` take a sequence of periodic returns.
The benchmark-relative metrics (`beta`, `alpha`, `information_ratio`, `up_capture`, `down_capture`) also take
a benchmark series of the same length.

| Function | Description |
| --- | --- |
| `sharpe_ratio` | annualised excess return over volatility |
| `sortino_ratio` | excess return over downside deviation |
| `downside_deviation` | annualised root-mean-square of returns below a target |
| `max_losing_streak` | longest run of consecutive negative-return periods |
| `max_drawdown` | worst peak-to-trough loss (negative fraction) |
| `max_drawdown_duration` | longest time spent below a prior peak, in periods |
| `value_at_risk`, `cvar` | historical VaR / expected shortfall, as positive loss fractions |
| `annualized_return`, `annualized_volatility` | CAGR and annualised sample std |
| `calmar_ratio` | annualised return over absolute max drawdown |
| `recovery_factor` | total compounded return over absolute max drawdown |
| `martin_ratio` | annualised return over the ulcer index |
| `burke_ratio` | annualised return over the root of summed squared drawdown-episode troughs |
| `gain_to_pain_ratio` | sum of returns over the absolute sum of the losses |
| `pain_index` | mean absolute drawdown |
| `pain_ratio` | annualised return over the pain index |
| `profit_factor` | gross gains over gross losses |
| `payoff_ratio` | average win over average loss |
| `kelly_fraction` | Kelly-optimal bet size from win rate and payoff ratio (unclipped) |
| `skewness`, `excess_kurtosis` | shape of the return distribution (0 for a normal) |
| `tail_ratio` | 95th percentile gain over 5th percentile loss |
| `omega_ratio` | gains over shortfalls relative to a threshold (default 0) |
| `ulcer_index` | RMS of drawdowns; penalises depth and duration |
| `beta`, `alpha` | sensitivity to, and annualised Jensen's alpha versus, a benchmark return series |
| `rolling_sharpe`, `rolling_volatility` | trailing-window Sharpe / annualised volatility arrays (NaN until the window fills) |
| `rolling_sortino` | Sortino ratio over each trailing window (NaN until the window fills) |
| `rolling_calmar` | Calmar ratio over each trailing window (NaN until the window fills) |
| `rolling_value_at_risk` | historical VaR over each trailing window (NaN until the window fills) |
| `rolling_cvar` | historical CVaR (expected shortfall) over each trailing window (NaN until the window fills) |
| `rolling_omega_ratio` | omega ratio (gains over shortfalls versus a threshold) over each trailing window (NaN until the window fills) |
| `rolling_tail_ratio` | tail ratio over each trailing window (NaN until the window fills) |
| `rolling_profit_factor` | gross gains over gross losses within each trailing window (NaN until the window fills) |
| `rolling_win_rate` | fraction of strictly positive returns over each trailing window (NaN until the window fills) |
| `rolling_skewness` | skewness of returns over each trailing window (NaN until the window fills) |
| `rolling_excess_kurtosis` | excess kurtosis of returns over each trailing window (NaN until the window fills) |
| `rolling_ulcer_index` | ulcer index over each trailing window (NaN until the window fills) |
| `rolling_gain_to_pain_ratio` | gain-to-pain ratio over each trailing window (NaN until the window fills) |
| `rolling_pain_index` | pain index (mean drawdown) over each trailing window (NaN until the window fills) |
| `rolling_recovery_factor` | recovery factor over each trailing window (NaN until the window fills) |
| `rolling_martin_ratio` | Martin ratio (annualised return / ulcer index) over each trailing window (NaN until the window fills) |
| `rolling_pain_ratio` | pain ratio (annualised return / pain index) over each trailing window (NaN until the window fills) |
| `rolling_burke_ratio` | Burke ratio (annualised return / root of summed squared drawdown troughs) over each trailing window (NaN until the window fills) |
| `rolling_payoff_ratio` | average win over average loss over each trailing window (NaN until the window fills) |
| `rolling_kelly_fraction` | Kelly-optimal fraction of capital (unclipped) over each trailing window (NaN until the window fills) |
| `rolling_max_drawdown_duration` | longest time spent below a prior peak, in periods, over each trailing window (NaN until the window fills) |
| `rolling_downside_deviation` | annualised downside deviation over each trailing window (NaN until the window fills) |
| `rolling_max_losing_streak` | longest losing streak over each trailing window (NaN until the window fills) |
| `rolling_annualized_return` | CAGR over each trailing window (NaN until the window fills) |
| `rolling_beta` | beta versus a benchmark over each trailing window (NaN until the window fills) |
| `rolling_alpha` | annualised Jensen's alpha versus a benchmark over each trailing window (NaN until the window fills) |
| `rolling_information_ratio` | annualised information ratio versus a benchmark over each trailing window (NaN until the window fills) |
| `rolling_max_drawdown` | worst drawdown inside each trailing window (NaN until the window fills) |
| `up_capture`, `down_capture` | strategy-to-benchmark geometric mean return ratio in periods the benchmark rose / fell |
| `rolling_up_capture`, `rolling_down_capture` | up / down capture over each trailing window (NaN until the window fills) |
| `information_ratio` | annualised active return over tracking error versus a benchmark |

`quantbt.report.summarize(returns)` bundles the headline statistics into a
dict and `format_report` renders it as a text table.
