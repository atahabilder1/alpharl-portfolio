"""
Technical indicators for feature engineering.
"""

import numpy as np
import pandas as pd


def calculate_rsi(prices, period=14):
    """Calculate Relative Strength Index."""
    delta = prices.diff()
    gain = (delta.where(delta > 0, 0)).rolling(window=period).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=period).mean()

    rs = gain / loss
    rsi = 100 - (100 / (1 + rs))
    return rsi


def calculate_macd(prices, fast=12, slow=26, signal=9):
    """Calculate MACD indicator."""
    ema_fast = prices.ewm(span=fast, adjust=False).mean()
    ema_slow = prices.ewm(span=slow, adjust=False).mean()

    macd = ema_fast - ema_slow
    signal_line = macd.ewm(span=signal, adjust=False).mean()
    histogram = macd - signal_line

    return pd.DataFrame({
        'macd': macd,
        'signal': signal_line,
        'histogram': histogram
    })


def calculate_bollinger_bands(prices, period=20, std_dev=2):
    """Calculate Bollinger Bands."""
    sma = prices.rolling(window=period).mean()
    std = prices.rolling(window=period).std()

    upper_band = sma + (std * std_dev)
    lower_band = sma - (std * std_dev)

    return pd.DataFrame({
        'upper': upper_band,
        'middle': sma,
        'lower': lower_band
    })


def calculate_moving_averages(prices, windows=[20, 50, 200]):
    """Calculate multiple moving averages."""
    mas = {}
    for window in windows:
        mas[f'ma_{window}'] = prices.rolling(window=window).mean()
    return pd.DataFrame(mas)


def calculate_volatility(returns, window=20):
    """Calculate rolling volatility."""
    return returns.rolling(window=window).std() * np.sqrt(252)


def calculate_momentum(prices, period=10):
    """Calculate momentum indicator."""
    return prices.pct_change(periods=period)


def calculate_all_indicators(prices, returns):
    """Calculate all technical indicators."""
    indicators = {}

    for asset in prices.columns:
        asset_prices = prices[asset]
        asset_returns = returns[asset]

        # RSI
        indicators[f'{asset}_rsi'] = calculate_rsi(asset_prices)

        # MACD
        macd_data = calculate_macd(asset_prices)
        indicators[f'{asset}_macd'] = macd_data['macd']
        indicators[f'{asset}_macd_signal'] = macd_data['signal']

        # Bollinger Bands
        bb_data = calculate_bollinger_bands(asset_prices)
        indicators[f'{asset}_bb_position'] = (asset_prices - bb_data['lower']) / (bb_data['upper'] - bb_data['lower'])

        # Moving Averages
        ma_data = calculate_moving_averages(asset_prices, windows=[20, 50])
        indicators[f'{asset}_ma_20'] = ma_data['ma_20']
        indicators[f'{asset}_ma_50'] = ma_data['ma_50']

        # Volatility
        indicators[f'{asset}_volatility'] = calculate_volatility(asset_returns)

        # Momentum
        indicators[f'{asset}_momentum'] = calculate_momentum(asset_prices)

    return pd.DataFrame(indicators)
