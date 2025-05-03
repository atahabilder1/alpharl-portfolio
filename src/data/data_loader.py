"""
Data loader for fetching market data from various sources.
"""

import yfinance as yf
import pandas as pd
import numpy as np
from datetime import datetime
from pathlib import Path


class MarketDataLoader:
    """Load market data for portfolio assets."""

    def __init__(self, assets, start_date, end_date, data_dir='data/raw'):
        self.assets = assets
        self.start_date = start_date
        self.end_date = end_date
        self.data_dir = Path(data_dir)
        self.data_dir.mkdir(parents=True, exist_ok=True)

    def fetch_data(self, reload=False):
        """Fetch price data for all assets."""
        cache_file = self.data_dir / f"prices_{self.start_date}_{self.end_date}.csv"

        if cache_file.exists() and not reload:
            print(f"Loading cached data from {cache_file}")
            return pd.read_csv(cache_file, index_col=0, parse_dates=True)

        print(f"Fetching data for {len(self.assets)} assets...")
        prices = {}

        for asset in self.assets:
            try:
                if asset in ['BTC', 'ETH']:
                    # Crypto assets - use -USD suffix
                    ticker = f"{asset}-USD"
                else:
                    ticker = asset

                print(f"  Downloading {asset}...")
                data = yf.download(ticker, start=self.start_date, end=self.end_date, progress=False)
                prices[asset] = data['Adj Close'] if 'Adj Close' in data.columns else data['Close']
            except Exception as e:
                print(f"  Error fetching {asset}: {e}")
                continue

        df = pd.DataFrame(prices)
        df = df.dropna()

        # Save to cache
        df.to_csv(cache_file)
        print(f"Data saved to {cache_file}")

        return df

    def calculate_returns(self, prices, method='log'):
        """Calculate returns from prices.

        Args:
            prices: DataFrame of asset prices
            method: 'log' for log returns or 'simple' for simple returns
        """
        if method == 'log':
            returns = np.log(prices / prices.shift(1))
        elif method == 'simple':
            returns = prices.pct_change()
        else:
            raise ValueError(f"Unknown method: {method}. Use 'log' or 'simple'")

        return returns.dropna()

    def load_processed_data(self):
        """Load prices and returns."""
        prices = self.fetch_data()
        returns = self.calculate_returns(prices)

        return {
            'prices': prices,
            'returns': returns
        }


def load_config_data(config):
    """Load data based on configuration."""
    # Combine all assets
    all_assets = (
        config['portfolio']['assets']['equities'] +
        config['portfolio']['assets']['fixed_income'] +
        config['portfolio']['assets']['alternatives']
    )

    loader = MarketDataLoader(
        assets=all_assets,
        start_date=config['data']['start_date'],
        end_date=config['data']['end_date']
    )

    return loader.load_processed_data()
