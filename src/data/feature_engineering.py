"""
Feature engineering and preprocessing for RL environment.
"""

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from src.utils.indicators import calculate_all_indicators


class FeatureEngineer:
    """Engineer features for RL state space."""

    def __init__(self, config=None):
        self.config = config or {}
        self.scaler = StandardScaler()
        self.fitted = False

    def create_features(self, prices, returns):
        """Create all features for the environment."""
        features = {}

        # Price history (normalized returns)
        features['price_history'] = returns

        # Technical indicators
        indicators = calculate_all_indicators(prices, returns)
        features['technical_indicators'] = indicators

        # Statistical features
        features['rolling_mean'] = returns.rolling(window=20).mean()
        features['rolling_std'] = returns.rolling(window=20).std()
        features['rolling_sharpe'] = features['rolling_mean'] / features['rolling_std']

        # Correlation features
        features['correlation_spy'] = returns.corrwith(returns['SPY'])

        # Volatility features
        features['realized_vol'] = returns.rolling(window=20).std() * np.sqrt(252)
        features['vol_ratio'] = features['realized_vol'] / features['realized_vol'].rolling(window=60).mean()

        return features

    def create_mock_project1_signals(self, returns):
        """
        Create mock signals from Project 1 (Market Intelligence ML).
        In production, these would come from trained models.
        """
        # Mock predicted returns (using lagged actual returns + noise)
        predicted_returns = returns.shift(1) * 0.7 + np.random.randn(*returns.shape) * 0.01

        # Mock directional signals (based on predicted returns)
        directional_signals = np.sign(predicted_returns)

        # Mock regime classification (simplified)
        rolling_returns = returns.rolling(window=60).mean()
        market_regime = pd.DataFrame(index=returns.index)
        market_regime['bull'] = (rolling_returns > 0.001).astype(float)
        market_regime['bear'] = (rolling_returns < -0.001).astype(float)
        market_regime['sideways'] = ((rolling_returns >= -0.001) & (rolling_returns <= 0.001)).astype(float)

        return {
            'predicted_returns': predicted_returns,
            'directional_signals': directional_signals,
            'market_regime': market_regime
        }

    def create_mock_project2_risk(self, returns):
        """
        Create mock risk metrics from Project 2 (FinRisk Analytics).
        In production, these would come from GARCH/VaR models.
        """
        # Mock volatility forecasts
        realized_vol = returns.rolling(window=20).std() * np.sqrt(252)
        vol_forecast_1d = realized_vol * (1 + np.random.randn(*realized_vol.shape) * 0.1)
        vol_forecast_5d = realized_vol * 1.1 * (1 + np.random.randn(*realized_vol.shape) * 0.1)

        # Mock VaR estimates
        var_95 = returns.rolling(window=60).quantile(0.05)
        var_99 = returns.rolling(window=60).quantile(0.01)

        # Mock correlation matrix (simplified - use rolling correlation)
        correlation_features = pd.DataFrame(index=returns.index)
        for col in returns.columns:
            correlation_features[f'{col}_corr_mean'] = returns[col].rolling(window=20).corr(returns.mean(axis=1))

        return {
            'vol_forecast_1d': vol_forecast_1d,
            'vol_forecast_5d': vol_forecast_5d,
            'var_95': var_95,
            'var_99': var_99,
            'correlation_features': correlation_features
        }

    def prepare_environment_data(self, prices, returns):
        """Prepare all data for environment."""
        # Base features
        features = self.create_features(prices, returns)

        # Integration signals from Projects 1 & 2
        if self.config.get('include_project1_signals', True):
            project1_signals = self.create_mock_project1_signals(returns)
            features['project1_signals'] = project1_signals

        if self.config.get('include_project2_risk', True):
            project2_risk = self.create_mock_project2_risk(returns)
            features['project2_risk'] = project2_risk

        return features

    def normalize_features(self, features_dict, fit=False):
        """Normalize features using StandardScaler."""
        normalized = {}

        for key, value in features_dict.items():
            if isinstance(value, dict):
                # Recursively normalize nested dictionaries
                normalized[key] = self.normalize_features(value, fit=fit)
            elif isinstance(value, pd.DataFrame):
                # Normalize DataFrames
                if fit:
                    normalized[key] = pd.DataFrame(
                        self.scaler.fit_transform(value.fillna(0)),
                        index=value.index,
                        columns=value.columns
                    )
                    self.fitted = True
                else:
                    normalized[key] = pd.DataFrame(
                        self.scaler.transform(value.fillna(0)),
                        index=value.index,
                        columns=value.columns
                    )
            else:
                normalized[key] = value

        return normalized
