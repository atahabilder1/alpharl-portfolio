"""
Training script for RL agents.
"""

import yaml
from pathlib import Path
from stable_baselines3.common.callbacks import EvalCallback, CheckpointCallback

def load_config(config_path='configs/config.yaml'):
    """Load configuration."""
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)

def setup_callbacks(eval_env, config):
    """Set up training callbacks."""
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

def train_agent(env, eval_env, config):
    """Train RL agent."""
    from src.agents.ppo_agent import PPOPortfolioAgent

    # Create agent
    agent = PPOPortfolioAgent(env, config)
    agent.create_model()

    # Setup callbacks
    callbacks = setup_callbacks(eval_env, config)

    # Train
    print("Starting training...")
    print(f"Total timesteps: {config['rl']['training']['total_timesteps']}")
    print(f"Eval frequency: {config['rl']['training']['eval_freq']}")

    agent.train(
        total_timesteps=config['rl']['training']['total_timesteps'],
        callback=callbacks
    )

    # Save final model
    agent.save('experiments/trained_models/final_model')
    print("Training complete!")
    print(f"Model saved to: experiments/trained_models/final_model")

    return agent
