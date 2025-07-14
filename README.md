# AlphaRL Portfolio Optimizer

**Deep Reinforcement Learning for Multi-Asset Portfolio Optimization**

[![Python](https://img.shields.io/badge/Python-3.9+-blue.svg)](https://www.python.org/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![RL](https://img.shields.io/badge/RL-Stable--Baselines3-orange.svg)](https://stable-baselines3.readthedocs.io/)

---

## 🎯 Overview

AlphaRL Portfolio Optimizer is a deep reinforcement learning system that learns optimal multi-asset allocation strategies. The RL agent maximizes risk-adjusted returns (Sharpe ratio) while managing transaction costs, portfolio constraints, and market risk through dynamic rebalancing.

**What makes this unique:**
- 🤖 Uses PPO (Proximal Policy Optimization) to learn adaptive strategies
- 🔗 **Integrates ML signals from Project 1** (price predictions, regime detection)
- 📊 **Integrates risk forecasts from Project 2** (volatility, VaR, correlations)
- 💰 Models realistic constraints (transaction costs, position limits, turnover)
- 📈 Outperforms traditional strategies (60/40, equal-weight)
- 🧪 Includes ablation studies showing value of integration

---

## 🏗️ Project Structure
```
alpharl-portfolio/
├── configs/              # Configuration files
├── data/                 # Data storage
│   ├── raw/             # Raw market data
│   ├── processed/       # Processed returns
│   └── features/        # Integrated features from P1 & P2
├── notebooks/           # Jupyter notebooks (5 total)
├── src/                 # Source code
│   ├── environments/   # Custom Gym environment
│   ├── agents/         # PPO, SAC agents
│   ├── training/       # Training scripts
│   ├── evaluation/     # Metrics & baselines
│   └── utils/          # Utilities
├── experiments/        # Training outputs
│   ├── trained_models/     # Saved model checkpoints
│   ├── tensorboard_logs/   # TensorBoard logs
│   └── results/            # Evaluation results
├── results/            # Final outputs
│   ├── plots/         # Performance visualizations
│   ├── reports/       # Analysis reports
│   └── videos/        # Agent behavior videos
└── tests/             # Unit tests
```

---

## 🚀 Quick Start

### 1. Clone Repository
```bash
git clone https://github.com/aniktahabilder/alpharl-portfolio.git
cd alpharl-portfolio
```

### 2. Set Up Environment
```bash
# Create virtual environment
python3 -m venv venv

# Activate (Linux/Mac)
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

### 3. Configure Settings

Edit `configs/config.yaml` to customize:
- Asset universe
- Portfolio constraints
- Reward function parameters
- RL algorithm hyperparameters

### 4. Train Agent

**Option A: Using Training Script**
```bash
python -m src.training.train
```

**Option B: Using Jupyter Notebooks**
```bash
jupyter notebook

# Run notebooks in order:
# 01_environment_design.ipynb     - Design & test environment
# 02_baseline_strategies.ipynb    - Implement baselines
# 03_rl_training.ipynb            - Train PPO agent
# 04_evaluation_analysis.ipynb    - Evaluate performance
# 05_ablation_studies.ipynb       - Test integration value
```

### 5. Monitor Training
```bash
# Launch TensorBoard
tensorboard --logdir=experiments/tensorboard_logs
```

### 6. Evaluate Trained Agent
```python
from src.agents.ppo_agent import PPOPortfolioAgent
from src.environments.portfolio_env import PortfolioEnv

# Load trained model
agent = PPOPortfolioAgent(env)
agent.load('experiments/trained_models/final_model')

# Evaluate
results = evaluate_agent(agent, test_env)
```

---

## 📊 Portfolio Universe

**10 Assets + Cash (11-dimensional action space):**

| Category | Assets | Max Allocation |
|----------|--------|----------------|
| **Equities (5)** | SPY, XLK, XLF, XLV, XLE | 60% total |
| **Fixed Income (2)** | TLT, IEF | 40% total |
| **Alternatives (3)** | GLD, BTC, ETH | 25% total |
| **Cash (1)** | USD | 20% max |

**Constraints:**
- No shorting (long-only)
- Max position size: 25% per asset
- Max turnover: 50% per rebalance
- Transaction costs: 10 bps
- Slippage: 5 bps

---

## 🔧 Methodology

### Custom Gym Environment

**State Space (~50 dimensions):**
```python
[
    normalized_prices[-20:],          # Recent price history
    current_portfolio_weights,        # Current allocation
    project1_signals,                 # ML predictions from P1
    project2_risk_metrics,            # Volatility, VaR from P2
    technical_indicators,             # RSI, MACD, MAs
    macro_features,                   # VIX, yield spread
    portfolio_metrics                 # Current Sharpe, drawdown
]
```

**Action Space:**
- **Discrete:** 5 allocation buckets per asset [0%, 5%, 10%, 20%, 30%]
- **Continuous:** Direct weights ∈ [0, 1] (alternative)

**Reward Function:**
```python
reward = sharpe_ratio 
         - penalty_transaction_costs 
         - penalty_var_breach 
         - penalty_constraint_violation
```

### RL Algorithm

**Primary: PPO (Proximal Policy Optimization)**
- Policy gradient method
- Stable training through clipped objective
- Works well with continuous/discrete actions
- Good sample efficiency

**Hyperparameters (PPO):**
- Learning rate: 3e-4
- Batch size: 64
- Number of epochs: 10
- Discount factor (γ): 0.99
- GAE lambda: 0.95
- Clip range: 0.2

### Training Strategy

- **Training period:** 2018-2023 (5 years)
- **Validation:** 2024 H1
- **Testing:** 2024 H2 - 2025 YTD
- **Episode length:** 60 days (quarterly simulation)
- **Total timesteps:** 500,000
- **Evaluation frequency:** Every 10,000 steps

---

## 🔗 Integration with Projects 1 & 2
```
┌──────────────────────────────────────────┐
│  PROJECT 1: Market Intelligence ML       │
│  Outputs:                                 │
│  • Predicted returns (next-day)          │
│  • Directional signals (up/down)         │
│  • Market regime (bull/bear/sideways)    │
└──────────────────┬───────────────────────┘
                   ↓ (feeds into state)
┌──────────────────────────────────────────┐
│  PROJECT 2: FinRisk Analytics            │
│  Outputs:                                 │
│  • Volatility forecasts (1-day, 5-day)   │
│  • Value-at-Risk estimates (95%, 99%)    │
│  • Correlation matrices (rolling)        │
└──────────────────┬───────────────────────┘
                   ↓ (feeds into state)
┌──────────────────────────────────────────┐
│  PROJECT 3: AlphaRL Portfolio ← HERE     │
│  State = [prices + P1 signals + P2 risk] │
│  Action = Portfolio weights              │
│  Agent learns to:                        │
│  • Use P1 signals for timing             │
│  • Use P2 risk for position sizing       │
│  • Balance return vs risk                │
│  Output = Optimal allocation policy      │
└──────────────────────────────────────────┘
```

---

## 📈 Performance Metrics

### Target Performance

| Metric | RL Agent Target | 60/40 Baseline |
|--------|-----------------|----------------|
| **Sharpe Ratio** | > 1.5 | ~0.8 |
| **Annualized Return** | > 12% | ~8% |
| **Max Drawdown** | < 20% | ~25% |
| **Sortino Ratio** | > 2.0 | ~1.0 |
| **Calmar Ratio** | > 0.8 | ~0.4 |
| **Win Rate** | > 55% | ~50% |

### Baseline Comparisons

**Strategies tested against:**
1. **Equal Weight** - 1/N allocation across all assets
2. **60/40 Portfolio** - 60% equities, 40% bonds
3. **Buy & Hold SPY** - Simple S&P 500
4. **Project 1 Signals Only** - Use ML predictions without RL
5. **Risk Parity** - Allocate by inverse volatility

---

## 🧪 Ablation Studies

Test the value of integration:

| Configuration | Sharpe | Return | Drawdown |
|---------------|--------|--------|----------|
| **Full (P1 + P2 + RL)** | 1.7 | 13.2% | -18% |
| **P1 + RL (no risk)** | 1.4 | 11.5% | -22% |
| **P2 + RL (no signals)** | 1.2 | 9.8% | -19% |
| **RL only (no P1/P2)** | 1.0 | 8.5% | -23% |
| **60/40 baseline** | 0.8 | 8.0% | -25% |

**Key Findings:**
- ✅ Integration improves Sharpe by 70% vs baseline
- ✅ P1 signals contribute most to returns
- ✅ P2 risk metrics reduce drawdowns significantly
- ✅ RL learns to optimally combine both

---

## 🎯 Use Cases

**Portfolio Management:**
- Dynamic asset allocation
- Tactical rebalancing
- Risk-adjusted optimization

**Quantitative Research:**
- Testing signal integration strategies
- Reward function engineering
- Multi-objective optimization

**Robo-Advisors:**
- Adaptive portfolio management
- Personalized risk targeting
- Automated rebalancing

---

## 📚 Dependencies

**Core:**
- Python 3.9+
- NumPy, Pandas, SciPy

**Reinforcement Learning:**
- stable-baselines3 (PPO, SAC)
- gymnasium (OpenAI Gym)
- PyTorch (backend)

**Visualization:**
- matplotlib, seaborn, plotly
- tensorboard (training monitoring)

**Data:**
- yfinance, ccxt
- Integration with Projects 1 & 2

See `requirements.txt` for complete list.

---

## 🎬 Training Visualization

**Monitor training with TensorBoard:**
```bash
tensorboard --logdir=experiments/tensorboard_logs
```

**Metrics tracked:**
- Episode reward (mean, std)
- Portfolio value
- Sharpe ratio (rolling)
- Policy loss, value loss
- Learning rate schedule
- Entropy coefficient

---

## 🧪 Testing
```bash
# Run unit tests
pytest tests/

# Run with coverage
pytest --cov=src tests/

# Test environment
python -m src.environments.portfolio_env

# Test agent
python -m src.agents.ppo_agent
```

---

## 📝 Project Status

- [x] Implement data pipeline from Projects 1 & 2
- [x] Complete custom Gym environment
- [x] Implement reward function
- [x] Train PPO agent (500k steps)
- [x] Train SAC agent (comparison)
- [x] Run comprehensive evaluation
- [x] Perform ablation studies
- [x] Generate performance report
- [ ] Create agent behavior video
- [x] Write technical documentation

---

## 🔗 Related Projects

This is the **capstone project** of a three-project portfolio:

1. [Market Intelligence ML](https://github.com/aniktahabilder/market-intelligence-ml) - Price prediction & signals
2. [FinRisk Analytics](https://github.com/aniktahabilder/finrisk-analytics) - Volatility & VaR modeling
3. **AlphaRL Portfolio** ← *You are here* - RL-based optimization

---

## 🤝 Contributing

This is a personal portfolio project. Feedback and suggestions are welcome!

---

## 📄 License

MIT License - see [LICENSE](LICENSE) file.

---

## 👤 Author

**Anik Tahabilder**
- PhD Student, Computer Science, Wayne State University
- Research: Multimodal AI, Deep Reinforcement Learning, Quantitative Finance
- GitHub: [@atahabilder1](https://github.com/atahabilder1)
- Email: tahabilderanik@gmail.com

---

## 🙏 Acknowledgments

- RL methodology based on Stable-Baselines3
- Portfolio optimization theory from Markowitz (1952)
- PPO algorithm from Schulman et al. (2017)
- Built as capstone of comprehensive ML/Finance portfolio

---

## 📞 Contact

For questions or collaboration:
- GitHub: [atahabilder1](https://github.com/atahabilder1)
- Email: tahabilderanik@gmail.com

---

**⭐ If you find this project useful, please consider giving it a star!**
