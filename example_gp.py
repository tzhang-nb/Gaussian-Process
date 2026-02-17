import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

from gaussian_process import GaussianProcessRegressor


def main():
    rng = np.random.default_rng(0)

    X_train = np.linspace(0.0, 8.0, 20)[:, None]
    y_true = np.sin(X_train).ravel()
    y_train = y_true + 0.15 * rng.normal(size=X_train.shape[0])

    gp = GaussianProcessRegressor(
        length_scale=1.2,
        signal_variance=1.0,
        noise_variance=0.15**2,
    )
    gp.fit(X_train, y_train)

    X_test = np.linspace(-1.0, 9.0, 200)[:, None]
    mean, std = gp.predict(X_test, return_std=True)

    print("Log marginal likelihood:", round(gp.log_marginal_likelihood(), 4))
    print("First 5 predictions:")
    for i in range(5):
        print(
            f"x={X_test[i, 0]:.2f}, mean={mean[i]:.4f}, std={std[i]:.4f}"
        )

    plt.figure(figsize=(9, 5))
    plt.scatter(X_train[:, 0], y_train, color="black", s=28, label="Train data")
    plt.plot(X_test[:, 0], np.sin(X_test[:, 0]), "--", color="#888888", label="True sin(x)")
    plt.plot(X_test[:, 0], mean, color="#1f77b4", linewidth=2.0, label="GP mean")
    plt.fill_between(
        X_test[:, 0],
        mean - 1.96 * std,
        mean + 1.96 * std,
        color="#1f77b4",
        alpha=0.2,
        label="95% CI",
    )
    plt.title("Gaussian Process Regression (RBF Kernel)")
    plt.xlabel("x")
    plt.ylabel("y")
    plt.legend()
    plt.tight_layout()
    output_path = Path("gp_plot.png").resolve()
    plt.savefig(output_path, dpi=150)
    print(f"Saved plot to {output_path}")


if __name__ == "__main__":
    main()
