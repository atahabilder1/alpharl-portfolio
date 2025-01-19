"""
Main training script for AlphaRL Portfolio Optimizer.
"""

import yaml
import numpy as np
from pathlib import Path
from stable_baselines3.common.callbacks import EvalCallback, CheckpointCallback

from src.data.data_loader import load_config_data
from src.data.feature_engineering import FeatureEngineer
from src.environments.portfolio_env_v2 import EnhancedPortfolioEnv
from src.agents.ppo_agent import PPOPortfolioAgent
from src.agents.sac_agent import SACPortfolioAgent


def load_config(config_path='configs/config.yaml'):
    """Load configuration file."""
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    return config


def prepare_data(config):
    """Load and prepare data for training."""
    print("Loading market data...")
    data = load_config_data(config)

    print("Engineering features...")
    feature_engineer = FeatureEngineer(config.get('environment', {}).get('state_features', {}))
    features = feature_engineer.prepare_environment_data(data['prices'], data['returns'])

    # Split data
    train_end = config['data']['train_end']
    val_end = config['data']['val_end']

    train_prices = data['prices'][:train_end]
    train_returns = data['returns'][:train_end]

    val_prices = data['prices'][train_end:val_end]
    val_returns = data['returns'][train_end:val_end]

    # Filter features for train/val
    train_features = {}
    val_features = {}
    for key, value in features.items():
        if isinstance(value, dict):
            train_features[key] = {k: v[:train_end] for k, v in value.items()}
            val_features[key] = {k: v[train_end:val_end] for k, v in value.items()}
        else:
            train_features[key] = value[:train_end]
            val_features[key] = value[train_end:val_end]

    return {
        'train': {'prices': train_prices, 'returns': train_returns, 'features': train_features},
        'val': {'prices': val_prices, 'returns': val_returns, 'features': val_features}
    }


def create_environments(data, config):
    """Create training and evaluation environments."""
    env_config = config.get('environment', {})
    portfolio_config = config.get('portfolio', {})

    combined_config = {**env_config, **portfolio_config.get('constraints', {})}

    # Training environment
    train_env = EnhancedPortfolioEnv(
        prices_df=data['train']['prices'],
        returns_df=data['train']['returns'],
        features_dict=data['train']['features'],
        initial_balance=100000,
        transaction_cost=portfolio_config['costs']['transaction_cost'],
        slippage=portfolio_config['costs']['slippage'],
        config=combined_config
    )

    # Validation environment
    eval_env = EnhancedPortfolioEnv(
        prices_df=data['val']['prices'],
        returns_df=data['val']['returns'],
        features_dict=data['val']['features'],
        initial_balance=100000,
        transaction_cost=portfolio_config['costs']['transaction_cost'],
        slippage=portfolio_config['costs']['slippage'],
        config=combined_config
    )

    return train_env, eval_env


def setup_callbacks(eval_env, config):
    """Setup training callbacks."""
    # Create directories
    Path('experiments/trained_models/best').mkdir(parents=True, exist_ok=True)
    Path('experiments/trained_models/checkpoints').mkdir(parents=True, exist_ok=True)
    Path('experiments/results').mkdir(parents=True, exist_ok=True)

    # Evaluation callback
    eval_callback = EvalCallback(
        eval_env,
        best_model_save_path='experiments/trained_models/best',
        log_path='experiments/results',
        eval_freq=config['rl']['training']['eval_freq'],
        n_eval_episodes=config['rl']['training']['n_eval_episodes'],
        deterministic=True,
        render=False
    )

    # Checkpoint callback
    checkpoint_callback = CheckpointCallback(
        save_freq=config['rl']['training']['save_freq'],
        save_path='experiments/trained_models/checkpoints',
        name_prefix='ppo_portfolio'
    )

    return [eval_callback, checkpoint_callback]


def train_ppo_agent(train_env, eval_env, config):
    """Train PPO agent."""
    print("\n" + "="*60)
    print("Training PPO Agent")
    print("="*60)

    agent = PPOPortfolioAgent(train_env, config.get('rl', {}))
    agent.create_model()

    callbacks = setup_callbacks(eval_env, config)

    agent.train(
        total_timesteps=config['rl']['training']['total_timesteps'],
        callback=callbacks
    )

    # Save final model
    agent.save('experiments/trained_models/ppo_final')
    print("PPO training complete!")

    return agent


def train_sac_agent(train_env, eval_env, config):
    """Train SAC agent."""
    print("\n" + "="*60)
    print("Training SAC Agent")
    print("="*60)

    agent = SACPortfolioAgent(train_env, config.get('rl', {}))
    agent.create_model()

    callbacks = setup_callbacks(eval_env, config)

    agent.train(
        total_timesteps=config['rl']['training']['total_timesteps'],
        callback=callbacks
    )

    # Save final model
    agent.save('experiments/trained_models/sac_final')
    print("SAC training complete!")

    return agent


def main():
    """Main training pipeline."""
    print("AlphaRL Portfolio Optimizer - Training Pipeline")
    print("="*60)

    # Load configuration
    config = load_config()

    # Prepare data
    data = prepare_data(config)

    # Create environments
    train_env, eval_env = create_environments(data, config)

    # Train agent based on config
    algorithm = config.get('rl', {}).get('algorithm', 'PPO')

    if algorithm == 'PPO':
        agent = train_ppo_agent(train_env, eval_env, config)
    elif algorithm == 'SAC':
        agent = train_sac_agent(train_env, eval_env, config)
    else:
        raise ValueError(f"Unknown algorithm: {algorithm}")

    print("\n" + "="*60)
    print("Training Complete!")
    print("="*60)
    print(f"Models saved in: experiments/trained_models/")
    print(f"Logs saved in: experiments/tensorboard_logs/")
    print("\nTo view training progress:")
    print("  tensorboard --logdir=experiments/tensorboard_logs")


if __name__ == "__main__":
    main()
