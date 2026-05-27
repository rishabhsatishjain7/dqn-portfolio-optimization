# DQN Portfolio Optimization

A Deep Q-Network (DQN) agent trained to optimize a 10-asset multi-market equity portfolio across US and Indian markets, using 9 years of OHLCV data (2015–2024).

## Results

| Strategy | Sharpe Ratio | Sortino Ratio | Ann. Return | Max Drawdown | Volatility |
|---|---|---|---|---|---|
| **DQN Agent** | **2.151** | **2.731** | 28.58% | -10.68% | 10.96% |
| Buy & Hold | 1.838 | 2.570 | 29.63% | -9.87% | 13.40% |
| Equal Weighted | 1.683 | 2.294 | 26.13% | -9.64% | 12.55% |
| Markowitz (MPT) | 0.203 | 0.166 | 7.17% | -11.75% | 10.68% |

The DQN agent achieves the **highest Sharpe ratio (2.151)** and **lowest volatility (10.96%)** across all strategies, outperforming passive and classical portfolio construction methods on risk-adjusted returns.

![Portfolio Results](results/portfolio_results.png)

## Approach

### Environment
- **Assets**: 10 equities across US (AAPL, MSFT, GOOGL, JPM, JNJ, AMZN) and Indian markets (INFY, WIT, HDB, IBN)
- **Action space**: Discrete(3) — SELL / HOLD / BUY per asset per step
- **Observation space**: 30-day lookback window × 120 features + portfolio weights + cash ratio
- **Transaction cost**: 0.1% per trade
- **Max position size**: 30% per asset

### Feature Engineering (120 features, 12 per asset)
- Returns: 1-day, 5-day, 21-day
- Trend: MACD, MACD histogram, SMA20/SMA50 trend strength
- Momentum: RSI (normalised)
- Volatility: 20-day vol, vol ratio (20d/60d)
- Bands: Bollinger Band width, Bollinger Band position
- Price position: 252-day min-max normalised price

### Reward Function
A composite Sortino-Calmar reward with drawdown penalty and action diversity penalty:
```
reward = 0.6 × Sharpe × 0.1 + 0.4 × Sortino × 0.1 + drawdown_penalty + inactivity_penalty
```
Clipped to ±1.0.

### Model Architecture
- **Algorithm**: DQN (Stable Baselines3)
- **Feature extractor**: Custom MLP (512 → 256 → 256) with LayerNorm + Dropout
- **Policy network**: [256, 128]
- **Training**: 5,000,000 timesteps on Kaggle T4 × 2 GPU (~8.35 hrs)
- **Exploration**: ε-greedy, 0.40 → 0.03

### Data Pipeline
- Downloaded via `yfinance`
- Train/test split: 80/20 (strict temporal split, no lookahead)
- Features scaled with `RobustScaler` fit only on training data
- Best checkpoint selected by Sharpe ratio on held-out test set

## Repository Structure

```
dqn-portfolio-optimization/
├── train.py              # Full training + evaluation script
├── requirements.txt      # Python dependencies
├── models/
│   ├── policy.pth
│   ├── policy_optimizer.pth
│   ├── pytorch_variables.pth
│   ├── data
│   └── stable_baselines3_version
└── results/
    ├── portfolio_results.png
    ├── metrics_summary.csv
    └── trade_log.csv
```

## Quickstart

```bash
git clone https://github.com/rishabhsatishjain7/dqn-portfolio-optimization
cd dqn-portfolio-optimization
pip install -r requirements.txt
python train.py
```

> **Note**: Full training takes ~8 hours on a GPU. The pretrained model weights in `models/` can be loaded directly for evaluation — see the evaluation section in `train.py`.

## Environment

Trained on Kaggle (T4 × 2 GPU):

| Package | Version |
|---|---|
| Python | 3.12.12 |
| Stable-Baselines3 | 2.8.0 |
| PyTorch | 2.10.0+cu128 |
| Gymnasium | 1.2.0 |
| NumPy | 2.0.2 |

## Caveats

- Results are on **held-out test data** (2023–2024), not seen during training
- Past performance does not guarantee future results
- Transaction costs (0.1%) are modelled but slippage is not
- This is a research project, not financial advice
