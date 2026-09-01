# RL Trading System — BTC-USD

A reinforcement learning trading agent that trades BTC-USD on 1-hour candles. The agent uses PPO (Proximal Policy Optimization) to decide when to go long or short and where to place stop-loss and take-profit levels, trained and evaluated on real historical price data.

## What This Project Does

The system learns a trading policy from historical Bitcoin price action rather than following hand-coded rules. It engineers technical features from raw OHLCV data, discovers recurring market regimes using unsupervised clustering, then trains a reinforcement learning agent inside a custom trading environment that models realistic trading costs (commission and slippage). The trained agent is backtested on unseen data and evaluated using standard risk-adjusted trading metrics.

## How It Works

**1. Data Collection**
Six months of hourly BTC-USD candles are pulled via the `yfinance` API over a fixed historical window, so results are reproducible across machines and re-runs rather than shifting with a rolling "last 6 months" window.

**2. Feature Engineering**
From the raw OHLCV data, the pipeline computes:
- **RSI** (Relative Strength Index) — momentum, overbought/oversold signal
- **MACD** and signal line — trend direction and momentum shifts
- **Bollinger Bands** (width) — volatility regime
- **Candle-shape features** — body size, high-low range, upper/lower wicks, price change

**3. Pattern Discovery**
The data is split 80/20 into train and test sets. Features are standardized and clustered with **KMeans (k=6)** to identify recurring market regimes (e.g. high-volatility trending vs. low-volatility ranging conditions). The resulting cluster label is fed back into the agent as an additional feature, giving it a sense of "what kind of market this is" at each step.

**4. Custom Trading Environment**
A custom `Gymnasium` environment models the trading process:
- **Observation space**: market features + cluster label + current position + unrealized P&L + time in trade
- **Action space**: three continuous outputs — action type (hold / long / short / close), stop-loss distance (0.5%–3%), take-profit distance (1%–6%)
- **Reward**: measured in **R-multiples** (profit relative to risk taken) rather than raw dollars, so a trade that hits take-profit scores `+R` and a trade that hits stop-loss scores `-1R`
- **Trading costs**: 0.1% commission + 0.05% slippage applied per trade to reflect real execution costs

**5. Training & Backtesting**
A PPO agent (Stable-Baselines3) is trained for 100,000 timesteps on the training set, then evaluated on the held-out 20% test set it has never seen. The backtest tracks equity over time and produces a full trade log.

## Results

Backtest performance on the held-out test set:

| Metric | Value |
|---|---|
| Starting Equity | $10,000 |
| Final Equity | $11,399 |
| Total Return | 13.99% |
| Sharpe Ratio | 2.671 |
| Max Drawdown | -9.11% |
| Total Trades | 44 |
| Win Rate | 34.1% |
| Avg R-Multiple | 0.319R |
| Stop-Loss Hits | 28 |
| Take-Profit Hits | 14 |
| Manual Closes | 2 |

The win rate sitting below 50% is expected and not a weakness on its own — the strategy follows a "cut losses short, let winners run" profile, where fewer but larger wins (take-profit hits) outweigh more frequent, smaller losses (stop-loss hits). This is reflected in the positive average R-multiple.

## Visualizations

| | |
|---|---|
| ![Price Indicators](visualizations/price_indicators.png) | ![Cluster Regimes](visualizations/cluster_regimes.png) |
| Price action with RSI, MACD, and candle-based features | BTC price and volatility segmented by discovered market pattern |

![Backtest Results](visualizations/backtest_results.png)
*Equity curve and R-multiple distribution from the test-set backtest*

## Project Structure

```
rl_trading_system/
├── README.md
├── requirements.txt
├── .gitignore
├── LICENSE
├── notebooks/
│   └── trading_rl_system.ipynb
├── visualizations/
│   ├── price_indicators.png
│   ├── cluster_regimes.png
│   └── backtest_results.png
└── models/
    └── trading_ppo_model.zip
```

## Setup & Usage

**1. Clone the repository**
```bash
git clone https://github.com/teekshansalgotra-a11y/rl_trading_system.git
cd rl_trading_system
```

**2. Install dependencies**
```bash
pip install -r requirements.txt
```

**3. Run the notebook**
```bash
jupyter notebook notebooks/trading_rl_system.ipynb
```
Run all cells top to bottom (Restart & Run All is recommended) to reproduce data loading, feature engineering, clustering, training, and backtesting end to end.

## Reproducibility

All random processes — KMeans initialization and PPO training — are seeded (`SEED = 42`), and the historical data window is fixed rather than relative to the current date. Re-running the notebook end to end on any machine should reproduce the metrics above within minor floating-point tolerance.

## Known Limitations

- **Limited training budget**: 100,000 timesteps is modest for a 3-dimensional continuous action space; a longer training run (1M+ steps) would likely let the agent explore the policy space more thoroughly.
- **Fixed-percentage stop-loss/take-profit**: sizing is not volatility-adjusted (e.g. ATR-based), so it doesn't adapt to changing market conditions within a trade.
- **Single train/test split**: results reflect one historical window rather than walk-forward validation across multiple periods, so generalization to different market regimes (e.g. sustained bear markets) is untested.
- **Performance varies by window**: because the strategy is trained and evaluated on a single 6-month period, results can shift meaningfully on a different historical window — this is a data and training-budget constraint, not a bug.

## License

This project is licensed under the MIT License — see [LICENSE](LICENSE) for details.