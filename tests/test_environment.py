"""
Tests for portfolio environment.
"""

import pytest
import numpy as np
import pandas as pd
from src.environments.portfolio_env import PortfolioEnv
from src.environments.portfolio_env_v2 import EnhancedPortfolioEnv


def test_basic_environment():
    """Test basic environment functionality."""
    # Create dummy data
    dates = pd.date_range('2020-01-01', periods=100, freq='D')
    assets = ['SPY', 'TLT', 'GLD']
    prices = pd.DataFrame(
        np.random.randn(100, 3).cumsum(axis=0) + 100,
        index=dates,
        columns=assets
    )

    env = PortfolioEnv(data=prices, initial_balance=100000)

    # Test reset
    obs, info = env.reset()
    assert obs is not None
    assert len(obs) == env.observation_space.shape[0]

    # Test step
    action = env.action_space.sample()
    obs, reward, terminated, truncated, info = env.step(action)
    assert obs is not None
    assert isinstance(reward, (int, float))
    assert isinstance(terminated, bool)


def test_enhanced_environment():
    """Test enhanced environment with features."""
    # Create dummy data
    dates = pd.date_range('2020-01-01', periods=100, freq='D')
    assets = ['SPY', 'TLT', 'GLD']
    prices = pd.DataFrame(
        np.random.randn(100, 3).cumsum(axis=0) + 100,
        index=dates,
        columns=assets
    )
    returns = prices.pct_change().fillna(0)

    # Create dummy features
    features = {
        'technical_indicators': pd.DataFrame(
            np.random.randn(100, 21),  # 7 indicators * 3 assets
            index=dates
        )
    }

    config = {
        'episode_length': 30,
        'price_history_days': 20,
        'max_position_size': 0.25,
        'max_turnover': 0.50,
        'discrete_buckets': [0.0, 0.05, 0.10, 0.20, 0.30]
    }

    env = EnhancedPortfolioEnv(
        prices_df=prices,
        returns_df=returns,
        features_dict=features,
        config=config
    )

    # Test reset
    obs, info = env.reset()
    assert obs is not None
    assert len(obs) == env.observation_space.shape[0]

    # Test step
    action = env.action_space.sample()
    obs, reward, terminated, truncated, info = env.step(action)
    assert obs is not None
    assert isinstance(reward, (int, float))
    assert 'portfolio_value' in info


def test_action_to_weights():
    """Test action conversion to weights."""
    dates = pd.date_range('2020-01-01', periods=100, freq='D')
    assets = ['SPY', 'TLT', 'GLD']
    prices = pd.DataFrame(
        np.random.randn(100, 3).cumsum(axis=0) + 100,
        index=dates,
        columns=assets
    )

    env = PortfolioEnv(data=prices)

    # Test action conversion
    action = [0, 1, 2, 3]  # Some discrete action
    weights = env._action_to_weights(action)

    assert len(weights) == env.n_assets + 1
    assert np.isclose(weights.sum(), 1.0)
    assert all(weights >= 0)


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
