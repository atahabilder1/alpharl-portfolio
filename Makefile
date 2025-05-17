.PHONY: install train test clean lint format setup tensorboard

# Python interpreter
PYTHON := python3

# Virtual environment
VENV := venv
ACTIVATE := source $(VENV)/bin/activate

# Default target
all: setup install

# Setup virtual environment
setup:
	@echo "Setting up virtual environment..."
	$(PYTHON) -m venv $(VENV)
	@echo "Virtual environment created!"

# Install dependencies
install:
	@echo "Installing dependencies..."
	$(ACTIVATE) && pip install --upgrade pip
	$(ACTIVATE) && pip install -r requirements.txt
	@echo "Dependencies installed!"

# Train the RL agent
train:
	@echo "Starting training..."
	$(ACTIVATE) && $(PYTHON) train_model.py

# Run tests
test:
	@echo "Running tests..."
	$(ACTIVATE) && pytest tests/ -v

# Run tests with coverage
test-coverage:
	@echo "Running tests with coverage..."
	$(ACTIVATE) && pytest --cov=src tests/

# Clean generated files
clean:
	@echo "Cleaning generated files..."
	find . -type f -name "*.pyc" -delete
	find . -type d -name "__pycache__" -delete
	find . -type d -name "*.egg-info" -exec rm -rf {} +
	rm -rf .pytest_cache
	rm -rf .coverage
	rm -rf htmlcov
	@echo "Cleanup complete!"

# Clean everything including models and data
clean-all: clean
	@echo "Removing models and cached data..."
	rm -rf experiments/trained_models/*
	rm -rf experiments/tensorboard_logs/*
	rm -rf data/raw/*
	rm -rf data/processed/*
	@echo "Full cleanup complete!"

# Lint code
lint:
	@echo "Linting code..."
	$(ACTIVATE) && flake8 src/ --max-line-length=120

# Format code
format:
	@echo "Formatting code..."
	$(ACTIVATE) && black src/
	$(ACTIVATE) && isort src/

# Launch TensorBoard
tensorboard:
	@echo "Launching TensorBoard..."
	$(ACTIVATE) && tensorboard --logdir=experiments/tensorboard_logs --port=6006

# Create necessary directories
dirs:
	@echo "Creating project directories..."
	mkdir -p data/raw data/processed data/features
	mkdir -p experiments/trained_models/best experiments/trained_models/checkpoints
	mkdir -p experiments/tensorboard_logs experiments/results
	mkdir -p results/plots results/reports results/videos
	mkdir -p tests
	@echo "Directories created!"

# Download data
download-data:
	@echo "Downloading market data..."
	$(ACTIVATE) && $(PYTHON) -c "from src.data.data_loader import load_config_data; import yaml; config = yaml.safe_load(open('configs/config.yaml')); load_config_data(config)"

# Run Jupyter notebook
notebook:
	@echo "Starting Jupyter notebook..."
	$(ACTIVATE) && jupyter notebook

# Evaluate model
evaluate:
	@echo "Evaluating trained model..."
	$(ACTIVATE) && $(PYTHON) evaluate_model.py

# Quick start
quick-start: setup install dirs download-data
	@echo "Quick start complete! Run 'make train' to begin training."

# Help
help:
	@echo "AlphaRL Portfolio Optimizer - Makefile Commands"
	@echo "================================================"
	@echo "setup           - Create virtual environment"
	@echo "install         - Install dependencies"
	@echo "train           - Train RL agent"
	@echo "evaluate        - Evaluate trained model"
	@echo "test            - Run tests"
	@echo "test-coverage   - Run tests with coverage report"
	@echo "clean           - Remove generated files"
	@echo "clean-all       - Remove all generated files including models"
	@echo "lint            - Lint code with flake8"
	@echo "format          - Format code with black and isort"
	@echo "tensorboard     - Launch TensorBoard"
	@echo "dirs            - Create project directories"
	@echo "download-data   - Download market data"
	@echo "notebook        - Start Jupyter notebook"
	@echo "quick-start     - Complete setup and data download"
	@echo "help            - Show this help message"
