"""
Performance evaluation metrics.
"""

import numpy as np
import pandas as pd

def calculate_sharpe_ratio(returns, risk_free_rate=0.02):
    """Calculate annualized Sharpe ratio."""
    excess_returns = returns - risk_free_rate / 252
    return np.sqrt(252) * excess_returns.mean() / excess_returns.std()

def calculate_sortino_ratio(returns, risk_free_rate=0.02):
    """Calculate Sortino ratio (downside deviation)."""
    excess_returns = returns - risk_free_rate / 252
    downside_returns = returns[returns < 0]
    downside_std = np.sqrt(np.mean(downside_returns ** 2))
    return np.sqrt(252) * excess_returns.mean() / downside_std

def calculate_max_drawdown(returns):
    """Calculate maximum drawdown."""
    cum_returns = (1 + returns).cumprod()
    running_max = cum_returns.expanding().max()
    drawdown = (cum_returns - running_max) / running_max
    return drawdown.min()

def calculate_calmar_ratio(returns):
    """Calculate Calmar ratio (return / max drawdown)."""
    annual_return = (1 + returns.mean()) ** 252 - 1
    max_dd = abs(calculate_max_drawdown(returns))
    return annual_return / max_dd if max_dd != 0 else 0

def calculate_win_rate(returns):
    """Calculate percentage of positive return days."""
    return (returns > 0).sum() / len(returns)

def calculate_var(returns, confidence=0.95):
    """Calculate Value at Risk."""
    return returns.quantile(1 - confidence)


def calculate_cvar(returns, confidence=0.95):
    """Calculate Conditional Value at Risk (Expected Shortfall)."""
    var = calculate_var(returns, confidence)
    return returns[returns <= var].mean()


def evaluate_portfolio(returns):
    """Calculate all performance metrics."""
    metrics = {
        'sharpe_ratio': calculate_sharpe_ratio(returns),
        'sortino_ratio': calculate_sortino_ratio(returns),
        'calmar_ratio': calculate_calmar_ratio(returns),
        'max_drawdown': calculate_max_drawdown(returns),
        'annualized_return': (1 + returns.mean()) ** 252 - 1,
        'annualized_volatility': returns.std() * np.sqrt(252),
        'win_rate': calculate_win_rate(returns),
        'var_95': calculate_var(returns, 0.95),
        'cvar_95': calculate_cvar(returns, 0.95)
    }
    return metrics
