"""
Enhanced Portfolio Environment with full state observation and integration.
"""

import gymnasium as gym
from gymnasium import spaces
import numpy as np
import pandas as pd
from src.data.feature_engineering import FeatureEngineer


class EnhancedPortfolioEnv(gym.Env):
    """
    Enhanced multi-asset portfolio optimization environment.

    Integrates:
    - Price history and returns
    - Technical indicators
    - Project 1 ML signals (predictions, regime detection)
    - Project 2 risk metrics (volatility, VaR, correlations)
    """

    metadata = {'render_modes': ['human']}

    def __init__(self,
                 prices_df,
                 returns_df,
                 features_dict,
                 initial_balance=100000,
                 transaction_cost=0.001,
                 slippage=0.0005,
                 config=None):
        super().__init__()

        self.prices = prices_df
        self.returns = returns_df
        self.features = features_dict
        self.initial_balance = initial_balance
        self.transaction_cost = transaction_cost
        self.slippage = slippage
        self.config = config or {}

        # Asset information
        self.n_assets = len(self.prices.columns)
        self.asset_names = self.prices.columns.tolist()

        # Episode configuration
        self.episode_length = self.config.get('episode_length', 60)
        self.price_history_days = self.config.get('price_history_days', 20)

        # Portfolio constraints
        self.max_position_size = self.config.get('max_position_size', 0.25)
        self.max_turnover = self.config.get('max_turnover', 0.50)

        # Episode tracking
        self.current_step = 0
        self.episode_start_idx = 0
        self.max_start_idx = len(self.prices) - self.episode_length - self.price_history_days

        # Portfolio state
        self.balance = initial_balance
        self.portfolio_value = initial_balance
        self.portfolio_weights = np.zeros(self.n_assets + 1)
        self.portfolio_weights[-1] = 1.0  # Start with 100% cash

        # Performance tracking
        self.portfolio_values = []
        self.returns_history = []

        # Define action space: discrete buckets for each asset + cash
        action_buckets = self.config.get('action_buckets', 5)
        self.action_space = spaces.MultiDiscrete([action_buckets] * (self.n_assets + 1))

        # Define observation space
        obs_dim = self._calculate_obs_dim()
        self.observation_space = spaces.Box(
            low=-10.0,
            high=10.0,
            shape=(obs_dim,),
            dtype=np.float32
        )

    def _calculate_obs_dim(self):
        """Calculate observation space dimension."""
        dim = 0

        # Price history: returns for last N days * n_assets
        dim += self.price_history_days * self.n_assets

        # Current portfolio weights (including cash)
        dim += (self.n_assets + 1)

        # Technical indicators (per asset: RSI, MACD, BB, 2 MAs, vol, momentum)
        dim += self.n_assets * 7

        # Project 1 signals (predicted returns, directional, regime)
        if 'project1_signals' in self.features:
            dim += self.n_assets  # Predicted returns
            dim += self.n_assets  # Directional signals
            dim += 3  # Market regime (bull/bear/sideways)

        # Project 2 risk metrics (vol forecasts, VaR)
        if 'project2_risk' in self.features:
            dim += self.n_assets * 4  # vol_1d, vol_5d, var_95, var_99

        # Portfolio metrics
        dim += 5  # Current return, vol, Sharpe, drawdown, turnover

        return dim

    def reset(self, seed=None, options=None):
        """Reset environment to initial state."""
        super().reset(seed=seed)

        # Random start point in the data
        if self.max_start_idx > 0:
            self.episode_start_idx = np.random.randint(0, self.max_start_idx)
        else:
            self.episode_start_idx = 0

        self.current_step = 0
        self.balance = self.initial_balance
        self.portfolio_value = self.initial_balance
        self.portfolio_weights = np.zeros(self.n_assets + 1)
        self.portfolio_weights[-1] = 1.0  # Start with 100% cash

        self.portfolio_values = [self.initial_balance]
        self.returns_history = []

        return self._get_observation(), {}

    def step(self, action):
        """Execute one step in the environment."""
        # Get current index in data
        current_idx = self.episode_start_idx + self.price_history_days + self.current_step

        if current_idx >= len(self.returns):
            return self._get_observation(), 0, True, False, {}

        # Convert discrete action to weights
        target_weights = self._action_to_weights(action)

        # Apply constraints
        target_weights = self._apply_constraints(target_weights)

        # Calculate turnover
        turnover = np.abs(target_weights - self.portfolio_weights).sum()

        # Apply turnover constraint
        if turnover > self.max_turnover:
            # Scale down changes
            weight_change = target_weights - self.portfolio_weights
            target_weights = self.portfolio_weights + weight_change * (self.max_turnover / turnover)
            target_weights = target_weights / target_weights.sum()  # Renormalize

        # Calculate transaction costs
        weight_change = np.abs(target_weights - self.portfolio_weights)
        transaction_costs = (self.transaction_cost + self.slippage) * weight_change.sum() * self.portfolio_value

        # Rebalance portfolio
        old_weights = self.portfolio_weights.copy()
        self.portfolio_weights = target_weights

        # Get returns for this step
        asset_returns = self.returns.iloc[current_idx].values

        # Update portfolio value
        portfolio_return = np.dot(self.portfolio_weights[:-1], asset_returns)
        self.portfolio_value = self.portfolio_value * (1 + portfolio_return) - transaction_costs

        # Track performance
        self.portfolio_values.append(self.portfolio_value)
        self.returns_history.append(portfolio_return)

        # Calculate reward
        reward = self._calculate_reward(
            portfolio_return=portfolio_return,
            transaction_costs=transaction_costs,
            turnover=turnover,
            current_idx=current_idx
        )

        # Check if episode is done
        self.current_step += 1
        terminated = self.current_step >= self.episode_length
        truncated = False

        # Info dictionary
        info = {
            'portfolio_value': self.portfolio_value,
            'portfolio_return': portfolio_return,
            'transaction_costs': transaction_costs,
            'turnover': turnover,
            'weights': self.portfolio_weights.copy()
        }

        return self._get_observation(), reward, terminated, truncated, info

    def _get_observation(self):
        """Construct observation vector."""
        current_idx = self.episode_start_idx + self.price_history_days + self.current_step

        obs_parts = []

        # 1. Price history (returns for last N days)
        start_idx = max(0, current_idx - self.price_history_days)
        price_history = self.returns.iloc[start_idx:current_idx].values
        if len(price_history) < self.price_history_days:
            padding = np.zeros((self.price_history_days - len(price_history), self.n_assets))
            price_history = np.vstack([padding, price_history])
        obs_parts.append(price_history.flatten())

        # 2. Current portfolio weights
        obs_parts.append(self.portfolio_weights)

        # 3. Technical indicators (simplified - take latest values)
        if 'technical_indicators' in self.features:
            tech_ind = self.features['technical_indicators'].iloc[current_idx].values
            obs_parts.append(np.nan_to_num(tech_ind, nan=0.0))

        # 4. Project 1 signals
        if 'project1_signals' in self.features:
            p1_signals = self.features['project1_signals']
            pred_returns = p1_signals['predicted_returns'].iloc[current_idx].values
            directional = p1_signals['directional_signals'].iloc[current_idx].values
            regime = p1_signals['market_regime'].iloc[current_idx].values
            obs_parts.extend([np.nan_to_num(pred_returns, nan=0.0),
                            np.nan_to_num(directional, nan=0.0),
                            np.nan_to_num(regime, nan=0.0)])

        # 5. Project 2 risk metrics
        if 'project2_risk' in self.features:
            p2_risk = self.features['project2_risk']
            vol_1d = p2_risk['vol_forecast_1d'].iloc[current_idx].values
            vol_5d = p2_risk['vol_forecast_5d'].iloc[current_idx].values
            var_95 = p2_risk['var_95'].iloc[current_idx].values
            var_99 = p2_risk['var_99'].iloc[current_idx].values
            obs_parts.extend([np.nan_to_num(vol_1d, nan=0.0),
                            np.nan_to_num(vol_5d, nan=0.0),
                            np.nan_to_num(var_95, nan=0.0),
                            np.nan_to_num(var_99, nan=0.0)])

        # 6. Portfolio metrics
        portfolio_metrics = self._calculate_portfolio_metrics()
        obs_parts.append(portfolio_metrics)

        # Concatenate all parts
        observation = np.concatenate(obs_parts).astype(np.float32)

        # Clip to observation space bounds
        observation = np.clip(observation, -10.0, 10.0)

        return observation

    def _action_to_weights(self, action):
        """Convert discrete action to portfolio weights."""
        buckets = self.config.get('discrete_buckets', [0.0, 0.05, 0.10, 0.20, 0.30])
        weights = np.array([buckets[a] for a in action])

        # Normalize to sum to 1
        if weights.sum() > 0:
            weights = weights / weights.sum()
        else:
            weights[-1] = 1.0  # All cash if no allocation

        return weights

    def _apply_constraints(self, weights):
        """Apply portfolio constraints."""
        # Max position size constraint
        weights = np.minimum(weights, self.max_position_size)

        # Renormalize
        if weights.sum() > 0:
            weights = weights / weights.sum()
        else:
            weights[-1] = 1.0

        return weights

    def _calculate_reward(self, portfolio_return, transaction_costs, turnover, current_idx):
        """Calculate reward based on Sharpe ratio and penalties."""
        # Base reward: portfolio return
        reward = portfolio_return

        # Penalty for transaction costs
        cost_penalty = (transaction_costs / self.portfolio_value) * self.config.get('penalty_transaction_cost', 1.0)
        reward -= cost_penalty

        # Penalty for constraint violations
        constraint_penalty = 0.0
        if any(self.portfolio_weights[:-1] > self.max_position_size):
            constraint_penalty += 0.01 * self.config.get('penalty_constraint_violation', 5.0)
        reward -= constraint_penalty

        # Penalty for excessive turnover
        if turnover > self.max_turnover:
            turnover_penalty = 0.005 * self.config.get('penalty_transaction_cost', 1.0)
            reward -= turnover_penalty

        # Bonus for positive Sharpe ratio (if enough history)
        if len(self.returns_history) > 10:
            recent_returns = np.array(self.returns_history[-10:])
            if recent_returns.std() > 0:
                sharpe = recent_returns.mean() / recent_returns.std()
                reward += sharpe * 0.01

        return reward

    def _calculate_portfolio_metrics(self):
        """Calculate current portfolio performance metrics."""
        if len(self.returns_history) < 2:
            return np.zeros(5)

        returns_array = np.array(self.returns_history)

        # Current return
        current_return = returns_array[-1] if len(returns_array) > 0 else 0.0

        # Volatility
        volatility = returns_array.std() if len(returns_array) > 1 else 0.0

        # Sharpe ratio approximation
        sharpe = (returns_array.mean() / volatility) if volatility > 0 else 0.0

        # Drawdown
        portfolio_values = np.array(self.portfolio_values)
        running_max = np.maximum.accumulate(portfolio_values)
        drawdown = (portfolio_values[-1] - running_max[-1]) / running_max[-1] if len(running_max) > 0 else 0.0

        # Turnover (from last rebalance)
        turnover = 0.0

        return np.array([current_return, volatility, sharpe, drawdown, turnover])

    def render(self):
        """Render environment state."""
        current_idx = self.episode_start_idx + self.price_history_days + self.current_step
        print(f"Step: {self.current_step}/{self.episode_length}")
        print(f"Portfolio Value: ${self.portfolio_value:,.2f}")
        print(f"Return: {((self.portfolio_value / self.initial_balance) - 1) * 100:.2f}%")
        print(f"Weights: {self.portfolio_weights}")
