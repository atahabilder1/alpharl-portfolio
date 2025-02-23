"""
Evaluation script for trained AlphaRL models.
"""

import yaml
import argparse
from pathlib import Path

from src.data.data_loader import load_config_data
from src.data.feature_engineering import FeatureEngineer
from src.environments.portfolio_env_v2 import EnhancedPortfolioEnv
from src.agents.ppo_agent import PPOPortfolioAgent
from src.agents.sac_agent import SACPortfolioAgent
from src.evaluation.evaluate import compare_strategies
from src.utils.visualization import create_performance_report


def load_config(config_path='configs/config.yaml'):
    """Load configuration file."""
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    return config


def prepare_test_data(config):
    """Load and prepare test data."""
    print("Loading market data...")
    data = load_config_data(config)

    print("Engineering features...")
    feature_engineer = FeatureEngineer(config.get('environment', {}).get('state_features', {}))
    features = feature_engineer.prepare_environment_data(data['prices'], data['returns'])

    # Use validation period for testing
    val_end = config['data']['val_end']

    test_prices = data['prices'][val_end:]
    test_returns = data['returns'][val_end:]

    # Filter features for test
    test_features = {}
    for key, value in features.items():
        if isinstance(value, dict):
            test_features[key] = {k: v[val_end:] for k, v in value.items()}
        else:
            test_features[key] = value[val_end:]

    return {'prices': test_prices, 'returns': test_returns, 'features': test_features}


def create_test_environment(data, config):
    """Create test environment."""
    env_config = config.get('environment', {})
    portfolio_config = config.get('portfolio', {})

    combined_config = {**env_config, **portfolio_config.get('constraints', {})}

    test_env = EnhancedPortfolioEnv(
        prices_df=data['prices'],
        returns_df=data['returns'],
        features_dict=data['features'],
        initial_balance=100000,
        transaction_cost=portfolio_config['costs']['transaction_cost'],
        slippage=portfolio_config['costs']['slippage'],
        config=combined_config
    )

    return test_env


def evaluate_trained_model(model_path, algorithm, test_env):
    """Evaluate a trained model."""
    print(f"\nEvaluating {algorithm} model from {model_path}")

    if algorithm == 'PPO':
        agent = PPOPortfolioAgent(test_env)
    elif algorithm == 'SAC':
        agent = SACPortfolioAgent(test_env)
    else:
        raise ValueError(f"Unknown algorithm: {algorithm}")

    agent.load(model_path)

    # Compare against baselines
    results = compare_strategies(agent, test_env, n_episodes=10)

    return results


def main():
    """Main evaluation pipeline."""
    parser = argparse.ArgumentParser(description='Evaluate AlphaRL Portfolio Optimizer')
    parser.add_argument('--model', type=str, default='experiments/trained_models/ppo_final',
                        help='Path to trained model')
    parser.add_argument('--algorithm', type=str, default='PPO', choices=['PPO', 'SAC'],
                        help='Algorithm type')
    parser.add_argument('--config', type=str, default='configs/config.yaml',
                        help='Path to config file')

    args = parser.parse_args()

    print("AlphaRL Portfolio Optimizer - Evaluation")
    print("="*60)

    # Load configuration
    config = load_config(args.config)

    # Prepare test data
    data = prepare_test_data(config)

    # Create test environment
    test_env = create_test_environment(data, config)

    # Evaluate model
    results = evaluate_trained_model(args.model, args.algorithm, test_env)

    # Create performance report
    print("\nGenerating performance report...")
    create_performance_report(results['RL Agent'], save_dir='results/reports')

    print("\n" + "="*60)
    print("Evaluation Complete!")
    print("="*60)
    print(f"Results saved in: results/")


if __name__ == "__main__":
    main()
