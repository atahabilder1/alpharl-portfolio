"""
Visualization utilities for portfolio performance and analysis.
"""

import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import pandas as pd
from pathlib import Path


sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (12, 6)


def plot_portfolio_performance(portfolio_values, dates=None, save_path=None):
    """Plot portfolio value over time."""
    fig, ax = plt.subplots(figsize=(12, 6))

    if dates is not None:
        ax.plot(dates, portfolio_values, linewidth=2, label='Portfolio Value')
    else:
        ax.plot(portfolio_values, linewidth=2, label='Portfolio Value')

    ax.set_xlabel('Time')
    ax.set_ylabel('Portfolio Value ($)')
    ax.set_title('Portfolio Performance Over Time')
    ax.legend()
    ax.grid(True, alpha=0.3)

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Saved plot to {save_path}")

    plt.tight_layout()
    return fig


def plot_weights_evolution(weights_history, asset_names, save_path=None):
    """Plot portfolio weights evolution over time."""
    fig, ax = plt.subplots(figsize=(14, 7))

    weights_df = pd.DataFrame(weights_history, columns=asset_names)

    # Stacked area plot
    ax.stackplot(range(len(weights_df)), *[weights_df[col] for col in weights_df.columns],
                 labels=weights_df.columns, alpha=0.7)

    ax.set_xlabel('Time Step')
    ax.set_ylabel('Portfolio Weight')
    ax.set_title('Portfolio Allocation Over Time')
    ax.legend(loc='center left', bbox_to_anchor=(1, 0.5))
    ax.set_ylim([0, 1])

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Saved plot to {save_path}")

    plt.tight_layout()
    return fig


def plot_drawdown(portfolio_values, save_path=None):
    """Plot drawdown over time."""
    portfolio_values = np.array(portfolio_values)
    running_max = np.maximum.accumulate(portfolio_values)
    drawdown = (portfolio_values - running_max) / running_max

    fig, ax = plt.subplots(figsize=(12, 6))
    ax.fill_between(range(len(drawdown)), drawdown, 0, alpha=0.3, color='red')
    ax.plot(drawdown, color='red', linewidth=2)
    ax.set_xlabel('Time Step')
    ax.set_ylabel('Drawdown')
    ax.set_title('Portfolio Drawdown Over Time')
    ax.grid(True, alpha=0.3)

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Saved plot to {save_path}")

    plt.tight_layout()
    return fig


def plot_returns_distribution(returns, save_path=None):
    """Plot distribution of returns."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Histogram
    axes[0].hist(returns, bins=50, alpha=0.7, edgecolor='black')
    axes[0].axvline(returns.mean(), color='red', linestyle='--', linewidth=2, label=f'Mean: {returns.mean():.4f}')
    axes[0].set_xlabel('Returns')
    axes[0].set_ylabel('Frequency')
    axes[0].set_title('Returns Distribution')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    # Q-Q plot
    from scipy import stats
    stats.probplot(returns, dist="norm", plot=axes[1])
    axes[1].set_title('Q-Q Plot')
    axes[1].grid(True, alpha=0.3)

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Saved plot to {save_path}")

    plt.tight_layout()
    return fig


def plot_metrics_comparison(metrics_dict, save_path=None):
    """Plot comparison of metrics across different strategies."""
    strategies = list(metrics_dict.keys())
    metrics_names = list(metrics_dict[strategies[0]].keys())

    fig, axes = plt.subplots(2, 3, figsize=(16, 10))
    axes = axes.flatten()

    for idx, metric in enumerate(metrics_names[:6]):
        values = [metrics_dict[strategy][metric] for strategy in strategies]
        axes[idx].bar(strategies, values, alpha=0.7, edgecolor='black')
        axes[idx].set_title(metric.replace('_', ' ').title())
        axes[idx].set_ylabel('Value')
        axes[idx].tick_params(axis='x', rotation=45)
        axes[idx].grid(True, alpha=0.3, axis='y')

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Saved plot to {save_path}")

    plt.tight_layout()
    return fig


def plot_cumulative_returns(returns_dict, save_path=None):
    """Plot cumulative returns for multiple strategies."""
    fig, ax = plt.subplots(figsize=(12, 6))

    for strategy, returns in returns_dict.items():
        cumulative = (1 + returns).cumprod()
        ax.plot(cumulative, label=strategy, linewidth=2)

    ax.set_xlabel('Time')
    ax.set_ylabel('Cumulative Return')
    ax.set_title('Cumulative Returns Comparison')
    ax.legend()
    ax.grid(True, alpha=0.3)

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Saved plot to {save_path}")

    plt.tight_layout()
    return fig


def plot_correlation_matrix(returns_df, save_path=None):
    """Plot correlation matrix of asset returns."""
    corr_matrix = returns_df.corr()

    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(corr_matrix, annot=True, fmt='.2f', cmap='coolwarm',
                center=0, square=True, linewidths=1, cbar_kws={"shrink": 0.8})
    ax.set_title('Asset Returns Correlation Matrix')

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Saved plot to {save_path}")

    plt.tight_layout()
    return fig


def create_performance_report(results, save_dir='results/reports'):
    """Create comprehensive performance report with multiple plots."""
    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    print("Generating performance report...")

    # Portfolio performance
    if 'portfolio_values' in results:
        plot_portfolio_performance(
            results['portfolio_values'],
            dates=results.get('dates'),
            save_path=save_dir / 'portfolio_performance.png'
        )
        print("  ✓ Portfolio performance chart created")

    # Drawdown
    if 'portfolio_values' in results:
        plot_drawdown(
            results['portfolio_values'],
            save_path=save_dir / 'drawdown.png'
        )
        print("  ✓ Drawdown chart created")

    # Returns distribution
    if 'returns' in results:
        plot_returns_distribution(
            results['returns'],
            save_path=save_dir / 'returns_distribution.png'
        )
        print("  ✓ Returns distribution created")

    # Weights evolution
    if 'weights_history' in results and 'asset_names' in results:
        plot_weights_evolution(
            results['weights_history'],
            results['asset_names'],
            save_path=save_dir / 'weights_evolution.png'
        )
        print("  ✓ Weights evolution chart created")

    print(f"\n✓ Performance report completed in {save_dir}")
