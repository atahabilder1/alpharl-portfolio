"""
PPO agent for portfolio optimization.
"""

from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import EvalCallback, CheckpointCallback
import os

class PPOPortfolioAgent:
    """PPO agent wrapper for portfolio optimization."""
    
    def __init__(self, env, config=None):
        self.env = env
        self.config = config or {}
        self.model = None
        
    def create_model(self):
        """Create PPO model."""
        ppo_config = self.config.get('ppo', {})
        
        self.model = PPO(
            "MlpPolicy",
            self.env,
            learning_rate=ppo_config.get('learning_rate', 0.0003),
            n_steps=ppo_config.get('n_steps', 2048),
            batch_size=ppo_config.get('batch_size', 64),
            n_epochs=ppo_config.get('n_epochs', 10),
            gamma=ppo_config.get('gamma', 0.99),
            gae_lambda=ppo_config.get('gae_lambda', 0.95),
            clip_range=ppo_config.get('clip_range', 0.2),
            ent_coef=ppo_config.get('ent_coef', 0.01),
            verbose=1,
            tensorboard_log="experiments/tensorboard_logs"
        )
        return self.model
    
    def train(self, total_timesteps=500000, callback=None):
        """Train the agent."""
        if self.model is None:
            self.create_model()
        
        self.model.learn(
            total_timesteps=total_timesteps,
            callback=callback,
            progress_bar=True
        )
        return self.model
    
    def save(self, path):
        """Save trained model."""
        os.makedirs(os.path.dirname(path), exist_ok=True)
        self.model.save(path)
    
    def load(self, path):
        """Load trained model."""
        self.model = PPO.load(path, env=self.env)
        return self.model
    
    def predict(self, observation, deterministic=True):
        """Get action from trained model."""
        action, _ = self.model.predict(observation, deterministic=deterministic)
        return action
