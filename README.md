# Gaussian Process Regression (NumPy)

A lightweight Gaussian Process (GP) regression implementation built from scratch with NumPy.

## Features

- RBF (squared exponential) kernel
- Cholesky-based training (`fit`)
- Predictive mean + uncertainty (`predict`)
- Log marginal likelihood calculation
- Example script with visualization

## Repository Structure

- `gaussian_process.py`: core GP regressor implementation
- `example_gp.py`: training + prediction + plotting example
- `requirements.txt`: minimal dependencies

## Quick Start

```bash
# 1) Create and activate a virtual environment (optional but recommended)
python3 -m venv .venv
source .venv/bin/activate

# 2) Install dependencies
pip install -r requirements.txt

# 3) Run the demo
python3 example_gp.py
```

Running the demo will:

- print log marginal likelihood and sample predictions
- save a plot to `gp_plot.png`

## Usage

```python
from gaussian_process import GaussianProcessRegressor

gp = GaussianProcessRegressor(
    length_scale=1.2,
    signal_variance=1.0,
    noise_variance=1e-2,
)

gp.fit(X_train, y_train)
mean = gp.predict(X_test)
mean, std = gp.predict(X_test, return_std=True)
mean, cov = gp.predict(X_test, return_cov=True)
```

## Publish To GitHub

If this folder is already a local git repo, run:

```bash
git add .
git commit -m "Initial commit: Gaussian Process regression"
git branch -M main
git remote add origin <YOUR_GITHUB_REPO_URL>
git push -u origin main
```

If `origin` already exists, replace the remote URL:

```bash
git remote set-url origin <YOUR_GITHUB_REPO_URL>
```

## License

MIT License. See `LICENSE`.
