"""
Custom Gymnasium environment for portfolio optimization.
"""

import gymnasium as gym
from gymnasium import spaces
import numpy as np
import pandas as pd

class PortfolioEnv(gym.Env):
    """
    Multi-asset portfolio optimization environment.
    
    State: [prices, current_weights, ml_signals, risk_metrics, indicators]
    Action: Portfolio weights for each asset
    Reward: Risk-adjusted return (Sharpe ratio)
    """
    
    metadata = {'render_modes': ['human']}
    
    def __init__(self, 
                 data,
                 initial_balance=100000,
                 transaction_cost=0.001,
                 config=None):
        super().__init__()
        
        self.data = data
        self.initial_balance = initial_balance
        self.transaction_cost = transaction_cost
        self.config = config or {}
        
        # Asset information
        self.n_assets = len(data.columns)
        self.asset_names = data.columns.tolist()
        
        # Episode tracking
        self.current_step = 0
        self.episode_length = self.config.get('episode_length', 60)
        
        # Portfolio state
        self.balance = initial_balance
        self.portfolio_value = initial_balance
        self.holdings = np.zeros(self.n_assets)
        self.portfolio_weights = np.zeros(self.n_assets + 1)  # +1 for cash
        
        # Define action space: weights for each asset + cash
        # Discrete: 5 buckets per asset
        self.action_space = spaces.MultiDiscrete([5] * (self.n_assets + 1))
        
        # Define observation space
        # [price history (20 days * n_assets), current weights, indicators, etc.]
        obs_dim = 20 * self.n_assets + (self.n_assets + 1) + 10  # simplified
        self.observation_space = spaces.Box(
            low=-np.inf, 
            high=np.inf, 
            shape=(obs_dim,), 
            dtype=np.float32
        )
        
    def reset(self, seed=None, options=None):
        """Reset environment to initial state."""
        super().reset(seed=seed)
        
        self.current_step = 0
        self.balance = self.initial_balance
        self.portfolio_value = self.initial_balance
        self.holdings = np.zeros(self.n_assets)
        self.portfolio_weights = np.zeros(self.n_assets + 1)
        self.portfolio_weights[-1] = 1.0  # Start with 100% cash
        
        return self._get_observation(), {}
    
    def step(self, action):
        """Execute one step in the environment."""
        # Convert discrete action to weights
        weights = self._action_to_weights(action)
        
        # Calculate transaction costs
        weight_change = np.abs(weights - self.portfolio_weights)
        transaction_costs = self.transaction_cost * weight_change.sum() * self.portfolio_value
        
        # Rebalance portfolio
        self.portfolio_weights = weights
        
        # Get returns for this step
        returns = self._get_returns()
        
        # Update portfolio value
        portfolio_return = np.dot(self.portfolio_weights[:-1], returns)  # Exclude cash
        self.portfolio_value = self.portfolio_value * (1 + portfolio_return) - transaction_costs
        
        # Calculate reward
        reward = self._calculate_reward(portfolio_return, transaction_costs)
        
        # Check if episode is done
        self.current_step += 1
        terminated = self.current_step >= self.episode_length
        truncated = False
        
        return self._get_observation(), reward, terminated, truncated, {}
    
    def _get_observation(self):
        """Construct observation vector."""
        # Simplified - just return random obs for now
        return self.observation_space.sample()
    
    def _get_returns(self):
        """Get asset returns for current step."""
        # Simplified - return random returns
        return np.random.randn(self.n_assets) * 0.01
    
    def _action_to_weights(self, action):
        """Convert discrete action to portfolio weights."""
        buckets = [0.0, 0.05, 0.10, 0.20, 0.30]
        weights = np.array([buckets[a] for a in action])
        
        # Normalize to sum to 1
        if weights.sum() > 0:
            weights = weights / weights.sum()
        else:
            weights[-1] = 1.0  # All cash if no allocation
        
        return weights
    
    def _calculate_reward(self, portfolio_return, transaction_costs):
        """Calculate reward based on Sharpe ratio approximation."""
        # Simplified reward
        reward = portfolio_return - (transaction_costs / self.portfolio_value)
        return reward
    
    def render(self):
        """Render environment state."""
        print(f"Step: {self.current_step}, Portfolio Value: ${self.portfolio_value:,.2f}")
