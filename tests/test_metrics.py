"""
Tests for evaluation metrics.
"""

import pytest
import numpy as np
import pandas as pd
from src.evaluation.metrics import (
    calculate_sharpe_ratio,
    calculate_sortino_ratio,
    calculate_max_drawdown,
    calculate_calmar_ratio,
    calculate_win_rate,
    evaluate_portfolio
)


def test_sharpe_ratio():
    """Test Sharpe ratio calculation."""
    # Create mock returns
    returns = pd.Series([0.01, 0.02, -0.01, 0.03, 0.01])
    sharpe = calculate_sharpe_ratio(returns)
    assert isinstance(sharpe, float)
    assert not np.isnan(sharpe)


def test_sortino_ratio():
    """Test Sortino ratio calculation."""
    returns = pd.Series([0.01, 0.02, -0.01, 0.03, -0.02])
    sortino = calculate_sortino_ratio(returns)
    assert isinstance(sortino, float)


def test_max_drawdown():
    """Test maximum drawdown calculation."""
    returns = pd.Series([0.05, -0.03, -0.02, 0.04, 0.01])
    max_dd = calculate_max_drawdown(returns)
    assert isinstance(max_dd, float)
    assert max_dd <= 0  # Drawdown should be negative


def test_calmar_ratio():
    """Test Calmar ratio calculation."""
    returns = pd.Series([0.01, 0.02, -0.01, 0.03, 0.01])
    calmar = calculate_calmar_ratio(returns)
    assert isinstance(calmar, float)


def test_win_rate():
    """Test win rate calculation."""
    returns = pd.Series([0.01, -0.01, 0.02, -0.03, 0.01])
    win_rate = calculate_win_rate(returns)
    assert 0 <= win_rate <= 1
    assert win_rate == 0.6  # 3 out of 5 positive


def test_evaluate_portfolio():
    """Test comprehensive portfolio evaluation."""
    returns = pd.Series(np.random.randn(100) * 0.01)
    metrics = evaluate_portfolio(returns)

    assert 'sharpe_ratio' in metrics
    assert 'sortino_ratio' in metrics
    assert 'max_drawdown' in metrics
    assert 'calmar_ratio' in metrics
    assert 'annualized_return' in metrics
    assert 'win_rate' in metrics


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
