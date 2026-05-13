# RL Trading System

> Algorithmic trading using Reinforcement Learning — BTC-USD | PPO Agent | Custom Gymnasium Environment

---

## Overview

This project builds a complete reinforcement learning-based trading system from scratch. A PPO (Proximal Policy Optimization) agent is trained to trade Bitcoin on 1-hour candles, learning to enter long/short positions, manage risk via stop-loss and take-profit levels, and maximize risk-adjusted returns (R-multiples).

The system covers the full pipeline:
- Real OHLCV market data loading via Yahoo Finance
- Technical indicator feature engineering (RSI, MACD, Bollinger Bands)
- Unsupervised pattern discovery via KMeans clustering
- A custom Gymnasium trading environment with realistic costs
- PPO training via Stable-Baselines3
- Backtesting with equity curve and performance metrics

---

## Results (Representative Run)

| Metric | Value |
|---|---|
| Starting Equity | $10,000 |
| Final Equity | $10,153 |
| Total Return | +1.53% |
| Sharpe Ratio | 0.749 |
| Max Drawdown | -4.38% |
| Total Trades | 46 |
| Win Rate | 45.7% |
| Avg R-Multiple | +0.035R |

---

## System Architecture
Raw OHLCV Data (yfinance)
↓
Feature Engineering (RSI, MACD, BB, Candle features)
↓
Pattern Discovery (KMeans, 6 clusters)
↓
Custom RL Environment (Gymnasium)

11-dimensional observation space
3-dimensional continuous action space
R-multiple reward function
Commission + slippage simulation
↓
PPO Agent Training (Stable-Baselines3, 100K steps)
↓
Backtest on Held-Out Test Set (last 20%)


---

## Milestones

### Milestone 1 — Data & Feature Engineering
- Downloads 6 months of BTC-USD hourly data via `yfinance`
- Computes RSI, MACD, Bollinger Bands, and OHLCV candle features
- Visualizes price, momentum, and volatility signals

### Milestone 2 — Pattern Discovery
- 80/20 train/test split
- StandardScaler normalization of clustering features
- KMeans (k=6) fit on training data, predict on test data
- Cluster labels added as `pattern` feature for the RL agent

### Milestone 3 — Custom RL Environment
- **Observation space**: 8 market features + position state + unrealized PnL + steps in trade (11 total)
- **Action space**: 3-dimensional continuous — action type (hold/long/short/close), SL distance (0.5%–3%), TP distance (1%–6%)
- **Reward**: R-multiple based — TP hit = +R, SL hit = -1R, manual close = realized PnL / SL distance
- **Costs**: 0.1% commission + 0.05% slippage per trade
- Verified with 3 acceptance tests (hold, open/close, TP hit)

### Milestone 4 — Training & Backtest
- PPO agent trained for 100,000 timesteps on training data
- Evaluated on unseen test data
- Reports: total return, Sharpe ratio, max drawdown, win rate, R-multiple distribution
- Plots: equity curve + trade outcome histogram

---

## How to Run

**Runtime**: CPU (no GPU required)  
**Estimated time**: ~7–10 minutes end to end

1. Open the notebook in Google Colab or Jupyter
2. Run **Runtime → Restart and Run All**
3. All dependencies install automatically via `pip`
4. BTC data downloads automatically — no manual uploads needed
5. Training takes approximately 9 minutes on CPU
6. All metrics and plots appear inline at the end

---

## Design Decisions

| Component | Choice | Rationale |
|---|---|---|
| Asset | BTC-USD 1hr | High volatility, 24/7 market, no gaps, clean data |
| Data source | yfinance | Free, no API key, works directly in Colab |
| Indicators | RSI, MACD, Bollinger Bands | Momentum + trend + volatility coverage |
| Candle features | Body, Range, Wicks | Uses all 5 OHLCV columns, not just Close |
| Pattern discovery | KMeans (k=6) | Fast, interpretable, no labelled data required |
| RL framework | Gymnasium | Standard interface, required by Stable-Baselines3 |
| RL algorithm | PPO | Stable training, continuous action support, minimal tuning |
| Reward | R-multiples | Standardizes outcomes regardless of dollar size |
| Training steps | 100,000 | Fits within Colab CPU time constraints |

---

## Known Limitations

- **Training steps**: 100K is insufficient for a 3D continuous action space to fully explore. With a T4 GPU and 1M+ steps, the agent would have a more realistic chance of learning meaningful policies.
- **SL/TP sizing**: Fixed percentage distances don't adapt to volatility. ATR-based sizing would be more appropriate in high-volatility regimes.
- **Clustering variance**: KMeans cluster assignments can vary slightly between runs due to initialization sensitivity and library version differences. This is expected and does not indicate a bug — the pipeline remains valid within any single run.
- **Single train/test split**: A walk-forward validation approach (rolling monthly windows) would more rigorously test generalization to unseen market conditions.

---

## Future Work

- Train for 1M+ timesteps on a GPU runtime
- Replace fixed percentage SL/TP with ATR-based dynamic sizing
- Implement walk-forward validation across multiple time periods
- Test on out-of-distribution market regimes (e.g., 2022 BTC bear market)
- Replace KMeans with a time-series-aware clustering method (e.g., DTW)

---

## Project Structure
Trading_RL_System.ipynb   # Main notebook (all code, outputs, and write-up)
trading_ppo_model.zip     # Saved PPO model (generated after training)

---

## Author

**Teekshan Salgotra**  
Internship Task — Sleekcare Tech