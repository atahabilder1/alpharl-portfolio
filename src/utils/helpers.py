"""
Utility helper functions for the AlphaRL project.
"""

import numpy as np
import pandas as pd
from pathlib import Path
import json
import pickle


def save_results(results, filepath):
    """Save results to file (JSON or pickle)."""
    filepath = Path(filepath)
    filepath.parent.mkdir(parents=True, exist_ok=True)

    if filepath.suffix == '.json':
        # Convert numpy arrays to lists for JSON serialization
        serializable_results = {}
        for key, value in results.items():
            if isinstance(value, np.ndarray):
                serializable_results[key] = value.tolist()
            elif isinstance(value, pd.DataFrame):
                serializable_results[key] = value.to_dict()
            else:
                serializable_results[key] = value

        with open(filepath, 'w') as f:
            json.dump(serializable_results, f, indent=2)
    else:
        with open(filepath, 'wb') as f:
            pickle.dump(results, f)

    print(f"Results saved to {filepath}")


def load_results(filepath):
    """Load results from file."""
    filepath = Path(filepath)

    if filepath.suffix == '.json':
        with open(filepath, 'r') as f:
            results = json.load(f)
    else:
        with open(filepath, 'rb') as f:
            results = pickle.load(f)

    return results


def create_project_structure():
    """Create all necessary project directories."""
    directories = [
        'data/raw',
        'data/processed',
        'data/features',
        'experiments/trained_models/best',
        'experiments/trained_models/checkpoints',
        'experiments/tensorboard_logs',
        'experiments/results',
        'results/plots',
        'results/reports',
        'results/videos',
        'tests'
    ]

    for directory in directories:
        Path(directory).mkdir(parents=True, exist_ok=True)

    print("Project structure created successfully!")


def normalize_weights(weights):
    """Normalize weights to sum to 1."""
    if weights.sum() > 0:
        return weights / weights.sum()
    else:
        # If all zeros, return equal weights
        return np.ones_like(weights) / len(weights)


def calculate_portfolio_statistics(returns):
    """Calculate comprehensive portfolio statistics."""
    returns = np.array(returns)

    stats = {
        'mean_return': returns.mean(),
        'std_return': returns.std(),
        'total_return': (1 + returns).prod() - 1,
        'cumulative_return': (1 + returns).cumprod()[-1] - 1,
        'skewness': pd.Series(returns).skew(),
        'kurtosis': pd.Series(returns).kurtosis(),
        'best_day': returns.max(),
        'worst_day': returns.min(),
        'positive_days': (returns > 0).sum(),
        'negative_days': (returns < 0).sum(),
        'win_rate': (returns > 0).mean()
    }

    return stats


def format_performance_table(metrics_dict):
    """Format metrics dictionary as a nice table string."""
    df = pd.DataFrame(metrics_dict).T
    return df.to_string(float_format=lambda x: f'{x:.4f}')


def create_readme_badges():
    """Generate markdown badges for README."""
    badges = """
[![Python](https://img.shields.io/badge/Python-3.9+-blue.svg)](https://www.python.org/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![RL](https://img.shields.io/badge/RL-Stable--Baselines3-orange.svg)](https://stable-baselines3.readthedocs.io/)
[![Code style: black](https://img.shields.io/badge/code%20style-black-000000.svg)](https://github.com/psf/black)
"""
    return badges.strip()
