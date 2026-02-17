import numpy as np


class GaussianProcessRegressor:
    def __init__(self, length_scale=1.0, signal_variance=1.0, noise_variance=1e-2):
        self.length_scale = float(length_scale)
        self.signal_variance = float(signal_variance)
        self.noise_variance = float(noise_variance)
        self.X_train = None
        self.y_train = None
        self.L = None
        self.alpha = None

    def _rbf_kernel(self, X1, X2):
        X1 = np.atleast_2d(X1)
        X2 = np.atleast_2d(X2)
        sq_norms_1 = np.sum(X1**2, axis=1)[:, None]
        sq_norms_2 = np.sum(X2**2, axis=1)[None, :]
        sq_dists = sq_norms_1 + sq_norms_2 - 2.0 * (X1 @ X2.T)
        return self.signal_variance * np.exp(-0.5 * sq_dists / (self.length_scale**2))

    def fit(self, X_train, y_train):
        X_train = np.asarray(X_train, dtype=float)
        y_train = np.asarray(y_train, dtype=float).reshape(-1)

        if X_train.ndim == 1:
            X_train = X_train[:, None]
        if X_train.shape[0] != y_train.shape[0]:
            raise ValueError("X_train and y_train must have the same number of rows.")

        K = self._rbf_kernel(X_train, X_train)
        K = K + (self.noise_variance + 1e-10) * np.eye(X_train.shape[0])

        self.L = np.linalg.cholesky(K)
        self.alpha = np.linalg.solve(self.L.T, np.linalg.solve(self.L, y_train))
        self.X_train = X_train
        self.y_train = y_train
        return self

    def predict(self, X_test, return_cov=False, return_std=False):
        if self.X_train is None or self.alpha is None:
            raise RuntimeError("Call fit(...) before predict(...).")
        if return_cov and return_std:
            raise ValueError("Choose either return_cov=True or return_std=True, not both.")

        X_test = np.asarray(X_test, dtype=float)
        if X_test.ndim == 1:
            X_test = X_test[:, None]

        K_s = self._rbf_kernel(self.X_train, X_test)
        mean = K_s.T @ self.alpha

        v = np.linalg.solve(self.L, K_s)
        K_ss = self._rbf_kernel(X_test, X_test)
        cov = K_ss - v.T @ v

        cov = 0.5 * (cov + cov.T)

        if return_cov:
            return mean, cov
        if return_std:
            std = np.sqrt(np.maximum(np.diag(cov), 0.0))
            return mean, std
        return mean

    def log_marginal_likelihood(self):
        if self.X_train is None or self.L is None:
            raise RuntimeError("Call fit(...) before log_marginal_likelihood().")
        n = self.y_train.shape[0]
        log_det = 2.0 * np.sum(np.log(np.diag(self.L)))
        quad = self.y_train @ self.alpha
        return -0.5 * (quad + log_det + n * np.log(2.0 * np.pi))

