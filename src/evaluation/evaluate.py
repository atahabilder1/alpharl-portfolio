"""
Comprehensive evaluation framework for RL agents and baselines.
"""

import numpy as np
import pandas as pd
from src.evaluation.metrics import evaluate_portfolio
from src.evaluation.baselines import EqualWeightStrategy, SixtyFortyStrategy, BuyAndHoldStrategy


def evaluate_agent(agent, env, n_episodes=10, deterministic=True):
    """Evaluate a trained RL agent."""
    all_returns = []
    all_values = []
    all_weights = []

    for episode in range(n_episodes):
        obs, _ = env.reset()
        done = False
        episode_returns = []
        episode_values = [env.initial_balance]
        episode_weights = []

        while not done:
            action, _ = agent.model.predict(obs, deterministic=deterministic)
            obs, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated

            if 'portfolio_return' in info:
                episode_returns.append(info['portfolio_return'])
            if 'portfolio_value' in info:
                episode_values.append(info['portfolio_value'])
            if 'weights' in info:
                episode_weights.append(info['weights'])

        all_returns.extend(episode_returns)
        all_values.append(episode_values)
        all_weights.extend(episode_weights)

    # Calculate metrics
    returns_array = np.array(all_returns)
    metrics = evaluate_portfolio(pd.Series(returns_array))

    results = {
        'returns': returns_array,
        'portfolio_values': all_values,
        'weights_history': all_weights,
        'metrics': metrics
    }

    return results


def evaluate_baseline_strategy(strategy, env, n_episodes=10):
    """Evaluate a baseline strategy."""
    all_returns = []
    all_values = []
    all_weights = []

    for episode in range(n_episodes):
        obs, _ = env.reset()
        done = False
        episode_returns = []
        episode_values = [env.initial_balance]
        episode_weights = []

        # Get strategy weights
        if isinstance(strategy, EqualWeightStrategy):
            weights = strategy.get_weights()
        elif isinstance(strategy, SixtyFortyStrategy):
            weights = strategy.get_weights(env.n_assets + 1)
        elif isinstance(strategy, BuyAndHoldStrategy):
            weights = strategy.get_weights()
        else:
            raise ValueError(f"Unknown strategy type: {type(strategy)}")

        # Convert to discrete action
        action = weights_to_action(weights, env.config.get('discrete_buckets', [0.0, 0.05, 0.10, 0.20, 0.30]))

        while not done:
            obs, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated

            if 'portfolio_return' in info:
                episode_returns.append(info['portfolio_return'])
            if 'portfolio_value' in info:
                episode_values.append(info['portfolio_value'])
            if 'weights' in info:
                episode_weights.append(info['weights'])

        all_returns.extend(episode_returns)
        all_values.append(episode_values)
        all_weights.extend(episode_weights)

    # Calculate metrics
    returns_array = np.array(all_returns)
    metrics = evaluate_portfolio(pd.Series(returns_array))

    results = {
        'returns': returns_array,
        'portfolio_values': all_values,
        'weights_history': all_weights,
        'metrics': metrics
    }

    return results


def weights_to_action(weights, buckets):
    """Convert continuous weights to discrete action."""
    action = []
    for w in weights:
        # Find closest bucket
        closest_idx = np.argmin(np.abs(np.array(buckets) - w))
        action.append(closest_idx)
    return action


def compare_strategies(agent, env, n_episodes=10):
    """Compare RL agent against baseline strategies."""
    print("Evaluating strategies...")

    results = {}

    # Evaluate RL agent
    print("  Evaluating RL Agent...")
    results['RL Agent'] = evaluate_agent(agent, env, n_episodes=n_episodes)

    # Evaluate baselines
    print("  Evaluating Equal Weight...")
    equal_weight = EqualWeightStrategy(env.n_assets + 1)
    results['Equal Weight'] = evaluate_baseline_strategy(equal_weight, env, n_episodes=n_episodes)

    print("  Evaluating 60/40...")
    equity_indices = list(range(5))  # First 5 assets are equities
    bond_indices = [5, 6]  # Next 2 are bonds
    sixty_forty = SixtyFortyStrategy(equity_indices, bond_indices)
    results['60/40'] = evaluate_baseline_strategy(sixty_forty, env, n_episodes=n_episodes)

    # Print comparison
    print("\n" + "="*80)
    print("Strategy Comparison")
    print("="*80)

    metrics_df = pd.DataFrame({
        strategy: results[strategy]['metrics']
        for strategy in results.keys()
    }).T

    print(metrics_df.to_string())
    print("="*80)

    return results
