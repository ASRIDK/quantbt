# quantbt

A small event-driven backtesting library with risk metrics, built in the open one PR at a time.

## Usage
```
quantbt run prices.csv --strategy sma --fast 10 --slow 30 --commission-bps 5 --json
```
`prices.csv` needs `date,open,high,low,close,volume` columns. Without `--json` a plain-text table is printed.

## Roadmap
- [x] Metrics: Sharpe, max drawdown
- [x] Data loader: CSV
- [x] Data loader: yfinance (`quantbt.data.load_yfinance`, `pip install quantbt[yfinance]`)
- [x] Event loop: market, signal, order, fill events
- [x] Portfolio and execution simulator with costs
- [x] Strategy API and example strategies
- [x] More risk metrics (Sortino, VaR, CVaR)
- [x] CLI and report generation
- [x] Mean-reversion (z-score) example strategy
- [x] Docs site (`mkdocs serve`, sources in `docs/`)
- [x] RSI example strategy
- [x] Donchian channel breakout strategy
- [x] EMA crossover strategy
- [x] Bollinger band strategy
- [x] MACD strategy
- [x] Stochastic oscillator strategy
- [x] Rate-of-change momentum strategy
- [x] Trailing stop-loss wrapper (`--trailing-stop`)
- [x] Rolling alpha metric (`rolling_alpha`)
- [x] Rolling information ratio metric (`rolling_information_ratio`)
- [x] Rolling up/down capture metrics (`rolling_up_capture`, `rolling_down_capture`)
- [x] Rolling Calmar ratio metric (`rolling_calmar`)
- [x] Rolling value at risk metric (`rolling_value_at_risk`)
- [x] Rolling CVaR metric (`rolling_cvar`)
- [x] Rolling omega ratio metric (`rolling_omega_ratio`)
- [x] Rolling win rate metric (`rolling_win_rate`)
- [x] Rolling tail ratio and profit factor metrics (`rolling_tail_ratio`, `rolling_profit_factor`)
- [x] Rolling skewness and excess kurtosis metrics (`rolling_skewness`, `rolling_excess_kurtosis`)
- [x] Rolling ulcer index and gain-to-pain metrics (`rolling_ulcer_index`, `rolling_gain_to_pain_ratio`)
- [x] Rolling pain index and recovery factor metrics (`rolling_pain_index`, `rolling_recovery_factor`)
- [x] Rolling Martin and pain ratio metrics (`rolling_martin_ratio`, `rolling_pain_ratio`)
- [x] Rolling Burke ratio metric (`rolling_burke_ratio`)
- [x] Rolling payoff ratio metric (`rolling_payoff_ratio`)
- [x] Rolling Kelly fraction metric (`rolling_kelly_fraction`)
- [x] Rolling max drawdown duration metric (`rolling_max_drawdown_duration`)
- [x] Rolling annualised return metric (`rolling_annualized_return`)
- [x] Downside deviation metrics (`downside_deviation`, `rolling_downside_deviation`)
- [x] Losing streak metrics (`max_losing_streak`, `rolling_max_losing_streak`)
