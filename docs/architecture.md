# AlphaRL Architecture Overview

## System Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                   AlphaRL Portfolio System                  │
├─────────────────────────────────────────────────────────────┤
│                                                             │
│  ┌──────────────┐    ┌──────────────┐    ┌──────────────┐ │
│  │  Data Layer  │───▶│ Feature Eng  │───▶│ Environment  │ │
│  └──────────────┘    └──────────────┘    └──────────────┘ │
│         │                   │                     │        │
│         ▼                   ▼                     ▼        │
│  ┌──────────────────────────────────────────────────────┐ │
│  │              RL Agent (PPO/SAC)                      │ │
│  └──────────────────────────────────────────────────────┘ │
│                              │                             │
│                              ▼                             │
│  ┌──────────────────────────────────────────────────────┐ │
│  │          Evaluation & Visualization                  │ │
│  └──────────────────────────────────────────────────────┘ │
└─────────────────────────────────────────────────────────────┘
```

## Components

### 1. Data Layer (`src/data/`)
- **data_loader.py**: Fetches market data from yfinance
- **feature_engineering.py**: Creates features for RL state space

### 2. Environment (`src/environments/`)
- **portfolio_env.py**: Basic Gym environment
- **portfolio_env_v2.py**: Enhanced environment with full integration

### 3. Agents (`src/agents/`)
- **ppo_agent.py**: Proximal Policy Optimization agent
- **sac_agent.py**: Soft Actor-Critic agent

### 4. Training (`src/training/`)
- **train.py**: Training utilities and callbacks

### 5. Evaluation (`src/evaluation/`)
- **metrics.py**: Performance metrics (Sharpe, Sortino, etc.)
- **baselines.py**: Baseline strategies
- **evaluate.py**: Evaluation framework

### 6. Utilities (`src/utils/`)
- **indicators.py**: Technical indicators (RSI, MACD, etc.)
- **visualization.py**: Plotting and visualization
- **helpers.py**: Utility functions

## State Space Design

The environment state includes:
- Price history (20-day returns)
- Current portfolio weights
- Technical indicators
- Project 1 signals (ML predictions)
- Project 2 risk metrics (volatility, VaR)
- Portfolio performance metrics

## Action Space

Discrete action space with 5 buckets per asset:
- 0%: No allocation
- 5%: Small allocation
- 10%: Medium allocation
- 20%: Large allocation
- 30%: Maximum single position

## Reward Function

```python
reward = portfolio_return
         - transaction_cost_penalty
         - constraint_violation_penalty
         - var_breach_penalty
         + sharpe_bonus
```

## Training Pipeline

1. Load and preprocess data
2. Create training/validation environments
3. Initialize RL agent (PPO or SAC)
4. Train with callbacks (evaluation, checkpointing)
5. Save trained model
6. Evaluate on test set
7. Compare against baselines
8. Generate reports and visualizations
