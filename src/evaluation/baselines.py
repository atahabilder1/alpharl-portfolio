"""
Baseline strategies for comparison.
"""

import numpy as np
import pandas as pd

class EqualWeightStrategy:
    """Equal weight allocation across all assets."""
    
    def __init__(self, n_assets):
        self.n_assets = n_assets
    
    def get_weights(self):
        """Return equal weights."""
        return np.ones(self.n_assets) / self.n_assets

class SixtyFortyStrategy:
    """Traditional 60/40 stocks/bonds allocation."""
    
    def __init__(self, equity_indices, bond_indices):
        self.equity_indices = equity_indices
        self.bond_indices = bond_indices
    
    def get_weights(self, n_assets):
        """Return 60/40 weights."""
        weights = np.zeros(n_assets)
        
        # 60% equities (split equally)
        for idx in self.equity_indices:
            weights[idx] = 0.60 / len(self.equity_indices)
        
        # 40% bonds (split equally)
        for idx in self.bond_indices:
            weights[idx] = 0.40 / len(self.bond_indices)
        
        return weights

class BuyAndHoldStrategy:
    """Buy and hold strategy."""

    def __init__(self, initial_weights):
        self.weights = initial_weights

    def get_weights(self):
        """Return fixed weights."""
        return self.weights


class RiskParityStrategy:
    """Risk parity allocation based on inverse volatility."""

    def __init__(self, volatilities):
        self.volatilities = volatilities

    def get_weights(self):
        """Return risk parity weights."""
        inv_vol = 1.0 / self.volatilities
        weights = inv_vol / inv_vol.sum()
        return weights
