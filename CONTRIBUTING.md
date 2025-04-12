# Contributing to AlphaRL Portfolio Optimizer

Thank you for your interest in contributing to this project!

## Development Setup

1. Fork the repository
2. Clone your fork:
   ```bash
   git clone https://github.com/YOUR_USERNAME/alpharl-portfolio.git
   cd alpharl-portfolio
   ```

3. Create a virtual environment:
   ```bash
   make setup
   make install
   ```

4. Create a new branch:
   ```bash
   git checkout -b feature/your-feature-name
   ```

## Code Style

- Follow PEP 8 guidelines
- Use type hints where appropriate
- Write docstrings for all functions and classes
- Format code with black: `make format`
- Lint code with flake8: `make lint`

## Testing

- Write tests for new features
- Run tests before submitting: `make test`
- Ensure coverage doesn't decrease: `make test-coverage`

## Pull Request Process

1. Update documentation if needed
2. Add tests for new functionality
3. Ensure all tests pass
4. Update the README.md if needed
5. Submit a pull request with a clear description

## Questions?

Feel free to open an issue for any questions or suggestions!
