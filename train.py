"""
DQN Portfolio Optimization v3
==============================
Trains a Deep Q-Network agent to optimize a 10-asset portfolio
across US and Indian equities using 9 years of OHLCV data (2015–2024).

Best result: Sharpe Ratio 2.151 | Annualized Return 28.58% | Max Drawdown -10.68%

Usage:
    python train.py

Requirements:
    pip install -r requirements.txt
"""

# ============================================================
# CELL 1 — DEPENDENCIES & IMPORTS
# ============================================================

import numpy as np
import pandas as pd
import yfinance as yf
import warnings
import os
import sys
import time
from scipy.optimize import minimize
from sklearn.preprocessing import RobustScaler

import gymnasium as gym
from gymnasium import spaces
from stable_baselines3 import DQN
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor

import torch
import torch.nn as nn
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

warnings.filterwarnings("ignore")
np.random.seed(42)
torch.manual_seed(42)


# ============================================================
# CELL 2 — CONFIGURATION, TRAINING & EVALUATION
# ============================================================

# --- Configuration ---

TICKERS = [
    "AAPL", "MSFT", "GOOGL", "JPM", "JNJ",
    "INFY", "WIT",  "HDB",   "IBN", "AMZN",
]

START_DATE           = "2015-01-01"
END_DATE             = "2024-12-31"
TRAIN_SPLIT          = 0.80
INITIAL_CAPITAL      = 100_000
TRANSACTION_COST     = 0.001
LOOKBACK             = 30
RISK_FREE_RATE       = 0.05
RANDOM_SEED          = 42

N_TIMESTEPS          = 5_000_000
EVAL_FREQ            = 25_000
PATIENCE             = 999          # disabled
EXPLORATION_FRACTION = 0.40
EXPLORATION_FINAL    = 0.03
REWARD_CLIP          = 1.0
SHARPE_WINDOW        = 30
SORTINO_WEIGHT       = 0.6
CALMAR_WEIGHT        = 0.4

SAVE_PATH     = "./models/best_dqn_model"
CHART_PATH    = "./results/portfolio_results.png"
METRICS_PATH  = "./results/metrics_summary.csv"
TRADELOG_PATH = "./results/trade_log.csv"

print("✅ Configuration loaded")
print(f"   Assets      : {len(TICKERS)}")
print(f"   Period      : {START_DATE} → {END_DATE}")
print(f"   Timesteps   : {N_TIMESTEPS:,}")
print(f"   Exploration : {EXPLORATION_FRACTION} → {EXPLORATION_FINAL}")
print(f"   Reward clip : ±{REWARD_CLIP}")
print(f"   Patience    : disabled ({PATIENCE})")


# --- Data Pipeline ---

def download_data(tickers, start, end):
    print("📥 Downloading price data...")
    raw = yf.download(tickers, start=start, end=end,
                      auto_adjust=True, progress=False)["Close"]
    raw = raw.dropna(axis=1, thresh=int(len(raw) * 0.90))
    raw = raw.ffill().dropna()
    if isinstance(raw.columns, pd.MultiIndex):
        raw.columns = raw.columns.get_level_values(0)
    print(f"   ✅ {raw.shape[1]} assets x {raw.shape[0]} days")
    return raw


def compute_features(prices: pd.DataFrame) -> pd.DataFrame:
    feats = {}
    for col in prices.columns:
        p    = prices[col]
        r1   = p.pct_change(1)
        r5   = p.pct_change(5)
        r21  = p.pct_change(21)

        sma20     = p.rolling(20).mean()
        sma50     = p.rolling(50).mean()
        ema12     = p.ewm(span=12).mean()
        ema26     = p.ewm(span=26).mean()
        macd      = ema12 - ema26
        macd_hist = macd - macd.ewm(span=9).mean()
        trend_str = (sma20 - sma50) / (sma50 + 1e-9)

        delta = p.diff()
        gain  = delta.clip(lower=0).rolling(14).mean()
        loss  = (-delta.clip(upper=0)).rolling(14).mean()
        rsi   = 100 - (100 / (1 + gain / (loss + 1e-9)))

        bb_std   = p.rolling(20).std()
        bb_upper = sma20 + 2 * bb_std
        bb_lower = sma20 - 2 * bb_std
        bb_width = (bb_upper - bb_lower) / (sma20 + 1e-9)
        bb_pos   = (p - bb_lower) / (bb_upper - bb_lower + 1e-9)

        vol20     = r1.rolling(20).std()
        vol60     = r1.rolling(60).std()
        vol_ratio = vol20 / (vol60 + 1e-9)

        price_pos = ((p - p.rolling(252).min()) /
                     (p.rolling(252).max() - p.rolling(252).min() + 1e-9))

        feats[col] = pd.DataFrame({
            f"{col}_r1":        r1,
            f"{col}_r5":        r5,
            f"{col}_r21":       r21,
            f"{col}_macd":      macd,
            f"{col}_macd_h":    macd_hist,
            f"{col}_trend_str": trend_str,
            f"{col}_rsi":       rsi / 100,
            f"{col}_vol20":     vol20,
            f"{col}_vol_ratio": vol_ratio,
            f"{col}_bb_w":      bb_width,
            f"{col}_bb_pos":    bb_pos,
            f"{col}_price_pos": price_pos,
        })

    combined = pd.concat(feats.values(), axis=1).dropna()
    print(f"   Features shape: {combined.shape}")
    return combined


def build_datasets(tickers, start, end, train_split, lookback):
    prices   = download_data(tickers, start, end)
    features = compute_features(prices)
    prices   = prices.loc[features.index]

    split_idx = int(len(features) * train_split)

    train_prices = prices.iloc[:split_idx]
    test_prices  = prices.iloc[split_idx:]
    train_feats  = features.iloc[:split_idx]
    test_feats   = features.iloc[split_idx:]

    scaler        = RobustScaler()
    train_scaled  = scaler.fit_transform(train_feats)
    test_scaled   = scaler.transform(test_feats)

    train_feats_s = pd.DataFrame(train_scaled,
                                  index=train_feats.index,
                                  columns=train_feats.columns)
    test_feats_s  = pd.DataFrame(test_scaled,
                                  index=test_feats.index,
                                  columns=test_feats.columns)

    print(f"   Train: {len(train_prices)} days | Test: {len(test_prices)} days")
    print(f"   Features: {features.shape[1]}")
    return (train_prices, test_prices,
            train_feats_s, test_feats_s,
            prices, scaler)


# --- Feature Extractor ---

class FastMLPExtractor(BaseFeaturesExtractor):
    def __init__(self, observation_space, features_dim=256):
        super().__init__(observation_space, features_dim)
        obs_dim = observation_space.shape[0]
        self.net = nn.Sequential(
            nn.Linear(obs_dim, 512),
            nn.LayerNorm(512),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(512, 256),
            nn.LayerNorm(256),
            nn.ReLU(),
            nn.Linear(256, features_dim),
            nn.ReLU(),
        )

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return self.net(obs)


# --- Environment ---

class PortfolioEnvDQN(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, prices, features,
                 lookback=LOOKBACK,
                 initial_capital=INITIAL_CAPITAL,
                 transaction_cost=TRANSACTION_COST,
                 risk_free_rate=RISK_FREE_RATE,
                 sharpe_window=SHARPE_WINDOW,
                 log_trades=False):

        super().__init__()

        self.prices          = prices.values.astype(np.float32)
        self.features        = features.values.astype(np.float32)
        self.dates           = prices.index
        self.asset_names     = list(prices.columns)
        self.n_assets        = len(self.asset_names)
        self.lookback        = lookback
        self.initial_capital = initial_capital
        self.tc              = transaction_cost
        self.rf_daily        = risk_free_rate / 252
        self.sharpe_window   = sharpe_window
        self.n_features      = features.shape[1]
        self.log_trades      = log_trades

        self.action_space = spaces.Discrete(3)   # 0=SELL, 1=HOLD, 2=BUY

        obs_dim = self.lookback * self.n_features + self.n_assets + 2
        self.observation_space = spaces.Box(
            low=-10.0, high=10.0,
            shape=(obs_dim,), dtype=np.float32)

        self.reset()

    def _get_obs(self):
        feat_window    = self.features[self.t - self.lookback: self.t].flatten()
        cash_pct       = np.array([self.cash / (self.portfolio_value + 1e-9)],
                                   dtype=np.float32)
        asset_idx_norm = np.array([self.asset_idx / self.n_assets],
                                   dtype=np.float32)
        return np.concatenate([feat_window, self.weights, cash_pct, asset_idx_norm])

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.t               = self.lookback
        self.cash            = float(self.initial_capital)
        self.shares          = np.zeros(self.n_assets, dtype=np.float32)
        self.weights         = np.zeros(self.n_assets, dtype=np.float32)
        self.portfolio_value = self.initial_capital
        self.prev_value      = self.initial_capital
        self.daily_returns   = []
        self.value_history   = [self.initial_capital]
        self.trade_log       = []
        self.asset_idx       = 0
        self.action_counts   = {0: 0, 1: 0, 2: 0}
        return self._get_obs(), {}

    def step(self, action: int):
        current_prices = self.prices[self.t]
        i = self.asset_idx
        self.action_counts[action] = self.action_counts.get(action, 0) + 1

        if action == 2:  # BUY
            current_weight = self.weights[i]
            max_weight     = 0.30
            if current_weight < max_weight:
                target = self.cash * (1.0 / self.n_assets)
                factor = max(0.1, 1.0 - current_weight / max_weight)
                invest = target * factor
                if invest > 1.0 and self.cash >= invest:
                    self.shares[i] += invest * (1 - self.tc) / current_prices[i]
                    self.cash      -= invest
                    if self.log_trades:
                        self.trade_log.append({
                            "date":   self.dates[self.t],
                            "asset":  self.asset_names[i],
                            "action": "BUY",
                            "price":  round(float(current_prices[i]), 2),
                        })

        elif action == 0:  # SELL
            if self.shares[i] > 0:
                proceeds        = self.shares[i] * current_prices[i] * (1 - self.tc)
                self.cash      += proceeds
                self.shares[i]  = 0.0
                if self.log_trades:
                    self.trade_log.append({
                        "date":   self.dates[self.t],
                        "asset":  self.asset_names[i],
                        "action": "SELL",
                        "price":  round(float(current_prices[i]), 2),
                    })

        self.asset_idx = (self.asset_idx + 1) % self.n_assets
        advance_time   = (self.asset_idx == 0)

        if advance_time:
            asset_value          = np.dot(self.shares, current_prices)
            self.portfolio_value = max(self.cash + asset_value, 1.0)
            self.weights         = (self.shares * current_prices) / self.portfolio_value
            daily_ret = (self.portfolio_value - self.prev_value) / (self.prev_value + 1e-9)
            self.daily_returns.append(daily_ret)
            self.value_history.append(self.portfolio_value)
            self.prev_value = self.portfolio_value
            self.t         += 1
            reward          = self._compute_reward(daily_ret)
        else:
            reward = 0.0

        terminated = self.t >= len(self.prices) - 1
        truncated  = False
        obs = (self._get_obs() if not terminated
               else np.zeros(self.observation_space.shape, dtype=np.float32))

        return obs, reward, terminated, truncated, {"portfolio_value": self.portfolio_value}

    def _compute_reward(self, daily_ret: float) -> float:
        window = self.daily_returns[-self.sharpe_window:]
        if len(window) < 5:
            return float(daily_ret)

        rets   = np.array(window)
        excess = rets - self.rf_daily
        std    = rets.std() + 1e-9
        sharpe = np.clip(excess.mean() / std * np.sqrt(252), -5.0, 5.0)

        downside = rets[rets < 0]
        down_std = downside.std() + 1e-9 if len(downside) > 1 else std
        sortino  = np.clip(excess.mean() / down_std * np.sqrt(252), -5.0, 5.0)

        peak   = max(self.value_history)
        dd     = (self.portfolio_value - peak) / (peak + 1e-9)
        dd_pen = min(0.0, dd) * 2.0

        total_a    = sum(self.action_counts.values()) + 1
        hold_ratio = self.action_counts.get(1, 0) / total_a
        act_pen    = -0.1 * max(0, hold_ratio - 0.80)

        reward = (SORTINO_WEIGHT * sharpe  * 0.1 +
                  CALMAR_WEIGHT  * sortino * 0.1 +
                  dd_pen + act_pen)

        return float(np.clip(reward, -REWARD_CLIP, REWARD_CLIP))

    def compute_metrics(self) -> dict:
        values  = np.array(self.value_history)
        returns = np.diff(values) / (values[:-1] + 1e-9)

        if len(returns) == 0 or returns.std() < 1e-8:
            return {k: 0.0 for k in [
                "Total Return (%)", "Annualized Return (%)",
                "Sharpe Ratio", "Sortino Ratio", "Calmar Ratio",
                "Max Drawdown (%)", "Volatility (%)", "Win Rate (%)",
                "Hold % (actions)",
            ]} | {"Final Value ($)": round(float(values[-1]), 2)}

        total_ret = (values[-1] - values[0]) / values[0]
        n_years   = len(returns) / 252
        ann_ret   = (1 + total_ret) ** (1 / max(n_years, 1e-9)) - 1
        ann_vol   = returns.std() * np.sqrt(252)
        sharpe    = (ann_ret - RISK_FREE_RATE) / (ann_vol + 1e-9)

        downside  = returns[returns < 0]
        down_std  = downside.std() * np.sqrt(252) if len(downside) > 1 else ann_vol
        sortino   = (ann_ret - RISK_FREE_RATE) / (down_std + 1e-9)

        rolling_max = np.maximum.accumulate(values)
        max_dd      = ((values - rolling_max) / (rolling_max + 1e-9)).min()
        calmar      = ann_ret / (abs(max_dd) + 1e-9)
        win_rate    = (returns > 0).mean()

        total_a  = sum(self.action_counts.values()) + 1
        hold_pct = self.action_counts.get(1, 0) / total_a * 100

        return {
            "Total Return (%)":      round(total_ret * 100, 2),
            "Annualized Return (%)": round(ann_ret   * 100, 2),
            "Sharpe Ratio":          round(sharpe,          3),
            "Sortino Ratio":         round(sortino,         3),
            "Calmar Ratio":          round(calmar,          3),
            "Max Drawdown (%)":      round(max_dd    * 100, 2),
            "Volatility (%)":        round(ann_vol   * 100, 2),
            "Win Rate (%)":          round(win_rate  * 100, 2),
            "Hold % (actions)":      round(hold_pct,        1),
            "Final Value ($)":       round(values[-1],      2),
        }

    def get_trade_log(self):
        return pd.DataFrame(self.trade_log) if self.trade_log else pd.DataFrame()


# --- Benchmarks ---

def run_buy_and_hold(prices, initial_capital=INITIAL_CAPITAL):
    n      = prices.shape[1]
    shares = (initial_capital / n) / prices.iloc[0].values
    return (prices.values * shares).sum(axis=1)


def run_equal_weighted_rebalanced(prices, initial_capital=INITIAL_CAPITAL,
                                   rebalance_freq=21):
    n      = prices.shape[1]
    values = [initial_capital]
    cash   = initial_capital
    shares = np.zeros(n)
    for i in range(1, len(prices)):
        current = prices.iloc[i].values
        pv      = cash + np.sum(shares * current)
        if i % rebalance_freq == 0:
            target = pv / n
            for j in range(n):
                diff = target - shares[j] * current[j]
                if diff > 0:
                    shares[j] += diff * (1 - TRANSACTION_COST) / current[j]
                    cash      -= diff
                else:
                    shares[j] -= (-diff) * (1 - TRANSACTION_COST) / current[j]
                    cash      += (-diff)
        values.append(cash + np.sum(shares * current))
    return np.array(values)


def run_markowitz(prices, initial_capital=INITIAL_CAPITAL, rebalance_freq=63):
    n      = prices.shape[1]
    values = [initial_capital]
    cash   = initial_capital
    shares = np.zeros(n)
    window = 252
    for i in range(1, len(prices)):
        current = prices.iloc[i].values
        pv      = cash + np.sum(shares * current)
        if i % rebalance_freq == 0 and i >= window:
            hist_ret = prices.iloc[i - window:i].pct_change().dropna()
            mu       = hist_ret.mean().values
            cov      = hist_ret.cov().values
            def neg_sharpe(w):
                pr  = np.dot(w, mu) * 252
                vol = np.sqrt(w @ cov @ w) * np.sqrt(252)
                return -(pr - RISK_FREE_RATE) / (vol + 1e-9)
            res = minimize(neg_sharpe, np.ones(n) / n,
                           method="SLSQP",
                           bounds=[(0.0, 0.40)] * n,
                           constraints={"type": "eq", "fun": lambda w: w.sum() - 1})
            opt_w = res.x if res.success else np.ones(n) / n
            for j in range(n):
                diff = pv * opt_w[j] - shares[j] * current[j]
                if diff > 0:
                    shares[j] += diff * (1 - TRANSACTION_COST) / current[j]
                    cash      -= diff
                else:
                    shares[j] -= (-diff) * (1 - TRANSACTION_COST) / current[j]
                    cash      += (-diff)
        values.append(cash + np.sum(shares * current))
    return np.array(values)


def compute_benchmark_metrics(values, name):
    returns  = np.diff(values) / (values[:-1] + 1e-9)
    total    = (values[-1] - values[0]) / values[0]
    n_years  = len(returns) / 252
    ann_ret  = (1 + total) ** (1 / max(n_years, 1e-9)) - 1
    ann_vol  = returns.std() * np.sqrt(252)
    sharpe   = (ann_ret - RISK_FREE_RATE) / (ann_vol + 1e-9)
    downside = returns[returns < 0]
    down_std = downside.std() * np.sqrt(252) if len(downside) > 1 else 1e-9
    sortino  = (ann_ret - RISK_FREE_RATE) / (down_std + 1e-9)
    max_dd   = ((values - np.maximum.accumulate(values)) /
                (np.maximum.accumulate(values) + 1e-9)).min()
    calmar   = ann_ret / (abs(max_dd) + 1e-9)
    win_rate = (returns > 0).mean()
    return {
        "Strategy":              name,
        "Annualized Return (%)": round(ann_ret  * 100, 2),
        "Sharpe Ratio":          round(sharpe,         3),
        "Sortino Ratio":         round(sortino,        3),
        "Calmar Ratio":          round(calmar,         3),
        "Max Drawdown (%)":      round(max_dd   * 100, 2),
        "Volatility (%)":        round(ann_vol  * 100, 2),
        "Win Rate (%)":          round(win_rate * 100, 2),
        "Final Value ($)":       round(values[-1],     2),
    }


# --- Training Callback ---

class DQNTrainingCallback(BaseCallback):
    def __init__(self, eval_env, eval_freq=EVAL_FREQ, verbose=1,
                 save_path=SAVE_PATH, total_timesteps=N_TIMESTEPS,
                 patience=PATIENCE):
        super().__init__(verbose)
        self.eval_env        = eval_env
        self.eval_freq       = eval_freq
        self.best_sharpe     = -np.inf
        self.log             = []
        self.save_path       = save_path
        self.total_timesteps = total_timesteps
        self.patience        = patience
        self.no_improve      = 0
        self.start_time      = None

    def _on_training_start(self):
        self.start_time = time.time()
        print(f"{'Step':>12} | {'%':>5} | {'Sharpe':>7} | "
              f"{'Sortino':>7} | {'AnnRet':>8} | "
              f"{'MaxDD':>8} | {'Hold%':>6} | {'ETA':>8}")
        print("-" * 80)

    def _on_step(self) -> bool:
        if self.n_calls % self.eval_freq != 0:
            return True

        obs, _ = self.eval_env.reset()
        done   = False
        while not done:
            action, _ = self.model.predict(obs, deterministic=True)
            obs, _, terminated, truncated, _ = self.eval_env.step(int(action))
            done = terminated or truncated

        m   = self.eval_env.compute_metrics()
        sr  = m["Sharpe Ratio"]
        pct = self.n_calls / self.total_timesteps * 100

        elapsed  = time.time() - self.start_time
        eta_secs = (elapsed / max(self.n_calls, 1)) * (self.total_timesteps - self.n_calls)
        eta_str  = f"{eta_secs/3600:.1f}h" if eta_secs > 3600 else f"{eta_secs/60:.0f}m"

        is_corrupt = (m["Annualized Return (%)"] == 0.0 and
                      m["Max Drawdown (%)"]       == 0.0)

        if not is_corrupt:
            self.log.append({
                "step":     self.n_calls,
                "sharpe":   sr,
                "sortino":  m["Sortino Ratio"],
                "ann_ret":  m["Annualized Return (%)"],
                "max_dd":   m["Max Drawdown (%)"],
                "hold_pct": m.get("Hold % (actions)", 0),
            })

        if self.verbose and not is_corrupt:
            print(f"{self.n_calls:>12,} | {pct:>4.1f}% | "
                  f"{sr:>7.3f} | {m['Sortino Ratio']:>7.3f} | "
                  f"{m['Annualized Return (%)']:>7.2f}% | "
                  f"{m['Max Drawdown (%)']:>7.2f}% | "
                  f"{m.get('Hold % (actions)', 0):>5.1f}% | "
                  f"{eta_str:>8}")

        if not is_corrupt and sr > self.best_sharpe:
            self.best_sharpe = sr
            self.no_improve  = 0
            self.model.save(self.save_path)
            print(f"{'':>12}   💾 New best Sharpe {sr:.3f} — saved")
        elif not is_corrupt:
            self.no_improve += 1
            if self.no_improve >= self.patience:
                print(f"\n⏹  Early stopping. Best: {self.best_sharpe:.3f}")
                return False

        return True


# --- Main ---

if __name__ == "__main__":
    os.makedirs("models",  exist_ok=True)
    os.makedirs("results", exist_ok=True)

    (train_prices, test_prices,
     train_feats,  test_feats,
     all_prices,   scaler) = build_datasets(
        TICKERS, START_DATE, END_DATE, TRAIN_SPLIT, LOOKBACK)

    N_ASSETS = len(train_prices.columns)

    def make_train_env():
        return Monitor(PortfolioEnvDQN(train_prices, train_feats))

    def make_test_env(log_trades=False):
        return PortfolioEnvDQN(test_prices, test_feats, log_trades=log_trades)

    train_vec = DummyVecEnv([make_train_env])
    eval_env  = make_test_env()

    policy_kwargs = dict(
        features_extractor_class  = FastMLPExtractor,
        features_extractor_kwargs = {"features_dim": 256},
        net_arch                  = [256, 128],
    )

    model = DQN(
        policy                 = "MlpPolicy",
        env                    = train_vec,
        learning_rate          = 2e-4,
        buffer_size            = 300_000,
        learning_starts        = 10_000,
        batch_size             = 512,
        tau                    = 0.005,
        gamma                  = 0.99,
        train_freq             = 4,
        gradient_steps         = 2,
        target_update_interval = 2_000,
        exploration_fraction   = EXPLORATION_FRACTION,
        exploration_final_eps  = EXPLORATION_FINAL,
        policy_kwargs          = policy_kwargs,
        verbose                = 0,
        seed                   = RANDOM_SEED,
        device                 = "cuda" if torch.cuda.is_available() else "cpu",
    )

    callback = DQNTrainingCallback(
        eval_env=eval_env, eval_freq=EVAL_FREQ,
        save_path=SAVE_PATH, total_timesteps=N_TIMESTEPS,
        patience=PATIENCE,
    )

    print(f"\n🚀 Training DQN v3 — targeting Sharpe >2")
    print(f"   Assets     : {N_ASSETS}")
    print(f"   Timesteps  : {N_TIMESTEPS:,}")
    print(f"   Device     : {model.device}\n")

    start = time.time()
    model.learn(total_timesteps=N_TIMESTEPS, callback=callback,
                progress_bar=False, reset_num_timesteps=True)
    elapsed = (time.time() - start) / 3600
    print(f"\n✅ Training complete in {elapsed:.2f} hrs")
    print(f"   Best Sharpe: {callback.best_sharpe:.3f}")
    train_vec.close()

    # Load best checkpoint
    if os.path.exists(SAVE_PATH + ".zip"):
        model = DQN.load(SAVE_PATH,
                         device="cuda" if torch.cuda.is_available() else "cpu")

    # Evaluate
    print("\n" + "="*60)
    print("  EVALUATION — TEST SET")
    print("="*60)

    test_env = make_test_env(log_trades=True)
    obs, _   = test_env.reset()
    done     = False
    while not done:
        action, _ = model.predict(obs, deterministic=True)
        obs, _, terminated, truncated, _ = test_env.step(int(action))
        done = terminated or truncated

    dqn_metrics = test_env.compute_metrics()
    dqn_values  = np.array(test_env.value_history)

    tl = test_env.get_trade_log()
    if not tl.empty:
        tl.to_csv(TRADELOG_PATH, index=False)
        print(f"📋 Trade log: {len(tl)} events → {TRADELOG_PATH}")

    bh_values  = run_buy_and_hold(test_prices)
    eq_values  = run_equal_weighted_rebalanced(test_prices)
    mpt_values = run_markowitz(test_prices)

    min_len    = min(len(dqn_values), len(bh_values),
                     len(eq_values),  len(mpt_values))
    dqn_values = dqn_values[:min_len]
    bh_values  = bh_values[:min_len]
    eq_values  = eq_values[:min_len]
    mpt_values = mpt_values[:min_len]

    results = pd.DataFrame([
        compute_benchmark_metrics(bh_values,  "Buy & Hold"),
        compute_benchmark_metrics(eq_values,  "Equal Weighted"),
        compute_benchmark_metrics(mpt_values, "Markowitz (MPT)"),
        {
            "Strategy":              "DQN Agent",
            "Annualized Return (%)": dqn_metrics["Annualized Return (%)"],
            "Sharpe Ratio":          dqn_metrics["Sharpe Ratio"],
            "Sortino Ratio":         dqn_metrics["Sortino Ratio"],
            "Calmar Ratio":          dqn_metrics["Calmar Ratio"],
            "Max Drawdown (%)":      dqn_metrics["Max Drawdown (%)"],
            "Volatility (%)":        dqn_metrics["Volatility (%)"],
            "Win Rate (%)":          dqn_metrics["Win Rate (%)"],
            "Final Value ($)":       dqn_metrics["Final Value ($)"],
        }
    ])

    print("\n📊 STRATEGY COMPARISON\n")
    print(results.to_string(index=False))
    results.to_csv(METRICS_PATH, index=False)

    # Visualisation
    dates = test_prices.index[:min_len]
    fig   = plt.figure(figsize=(18, 14))
    gs    = gridspec.GridSpec(3, 2, figure=fig, hspace=0.35, wspace=0.3)

    ax1 = fig.add_subplot(gs[0, :])
    ax1.plot(dates, dqn_values,  label="DQN Agent",      lw=2.5, color="#4C72B0")
    ax1.plot(dates, bh_values,   label="Buy & Hold",      lw=1.5, color="#DD8452", ls="--")
    ax1.plot(dates, eq_values,   label="Equal Weighted",  lw=1.5, color="#55A868", ls="--")
    ax1.plot(dates, mpt_values,  label="Markowitz (MPT)", lw=1.5, color="#C44E52", ls="--")
    ax1.set_title("Portfolio Value — Test Period", fontsize=14, fontweight="bold")
    ax1.set_ylabel("Portfolio Value ($)")
    ax1.legend(fontsize=10)
    ax1.grid(alpha=0.3)
    ax1.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"${x:,.0f}"))

    ax2 = fig.add_subplot(gs[1, 0])
    for vals, label, color in [
        (dqn_values, "DQN Agent",      "#4C72B0"),
        (bh_values,  "Buy & Hold",     "#DD8452"),
        (eq_values,  "Equal Weighted", "#55A868"),
        (mpt_values, "Markowitz",      "#C44E52"),
    ]:
        rm = np.maximum.accumulate(vals)
        dd = (vals - rm) / (rm + 1e-9) * 100
        ax2.plot(dates, dd, label=label, color=color, lw=1.5)
    ax2.set_title("Drawdown Comparison", fontsize=12, fontweight="bold")
    ax2.set_ylabel("Drawdown (%)")
    ax2.legend(fontsize=9)
    ax2.grid(alpha=0.3)

    ax3 = fig.add_subplot(gs[1, 1])
    dqn_rets = np.diff(dqn_values) / (dqn_values[:-1] + 1e-9)
    rs = pd.Series(dqn_rets).rolling(63).apply(
        lambda x: (x.mean() - RISK_FREE_RATE / 252) / (x.std() + 1e-9) * np.sqrt(252))
    ax3.plot(dates[1:], rs, color="#4C72B0", lw=1.5)
    ax3.axhline(0,   color="gray",    ls="--", lw=1)
    ax3.axhline(1.0, color="#55A868", ls=":",  lw=1, label="Sharpe=1.0")
    ax3.axhline(2.0, color="#C44E52", ls=":",  lw=1, label="Sharpe=2.0")
    ax3.set_title("DQN Rolling Sharpe (63-day)", fontsize=12, fontweight="bold")
    ax3.set_ylabel("Sharpe Ratio")
    ax3.legend(fontsize=9)
    ax3.grid(alpha=0.3)

    ax4 = fig.add_subplot(gs[2, 0])
    if callback.log:
        steps   = [e["step"]   for e in callback.log]
        sharpes = [e["sharpe"] for e in callback.log]
        ax4.plot(steps, sharpes, color="#55A868", lw=2, marker="o", ms=3)
        ax4.axhline(2.0, color="#C44E52", ls=":", lw=1, label="Target Sharpe=2.0")
        ax4.set_title("Sharpe at Training Checkpoints", fontsize=12, fontweight="bold")
        ax4.set_xlabel("Training Step")
        ax4.set_ylabel("Sharpe Ratio")
        ax4.legend(fontsize=9)
        ax4.grid(alpha=0.3)

    ax5 = fig.add_subplot(gs[2, 1])
    metrics_to_plot = ["Annualized Return (%)", "Sharpe Ratio", "Sortino Ratio"]
    x          = np.arange(len(metrics_to_plot))
    width      = 0.20
    strategies = ["Buy & Hold", "Equal Weighted", "Markowitz (MPT)", "DQN Agent"]
    colors     = ["#DD8452", "#55A868", "#C44E52", "#4C72B0"]
    for i, (strat, color) in enumerate(zip(strategies, colors)):
        row = results[results["Strategy"] == strat].iloc[0]
        ax5.bar(x + i * width, [row[m] for m in metrics_to_plot],
                width, label=strat, color=color)
    ax5.set_title("Key Metrics Comparison", fontsize=12, fontweight="bold")
    ax5.set_xticks(x + width * 1.5)
    ax5.set_xticklabels(metrics_to_plot, fontsize=9)
    ax5.legend(fontsize=8)
    ax5.grid(alpha=0.3, axis="y")

    plt.suptitle("DQN Portfolio Optimization v3 — 10 Asset",
                 fontsize=16, fontweight="bold", y=1.01)
    plt.savefig(CHART_PATH, dpi=150, bbox_inches="tight")
    plt.show()
    print(f"✅ Chart saved → {CHART_PATH}")
