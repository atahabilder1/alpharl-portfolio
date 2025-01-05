"""
SAC (Soft Actor-Critic) agent for portfolio optimization.
"""

from stable_baselines3 import SAC
from stable_baselines3.common.callbacks import EvalCallback, CheckpointCallback
import os


class SACPortfolioAgent:
    """SAC agent wrapper for portfolio optimization."""

    def __init__(self, env, config=None):
        self.env = env
        self.config = config or {}
        self.model = None

    def create_model(self):
        """Create SAC model."""
        sac_config = self.config.get('sac', {})

        self.model = SAC(
            "MlpPolicy",
            self.env,
            learning_rate=sac_config.get('learning_rate', 0.0003),
            buffer_size=sac_config.get('buffer_size', 100000),
            learning_starts=sac_config.get('learning_starts', 1000),
            batch_size=sac_config.get('batch_size', 256),
            tau=sac_config.get('tau', 0.005),
            gamma=sac_config.get('gamma', 0.99),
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
        self.model = SAC.load(path, env=self.env)
        return self.model

    def predict(self, observation, deterministic=True):
        """Get action from trained model."""
        action, _ = self.model.predict(observation, deterministic=deterministic)
        return action
