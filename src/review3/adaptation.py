import numpy as np
from scipy.linalg import fractional_matrix_power

class CORAL:
    def __init__(self, regularization=1e-5):
        self.regularization = regularization
        self.source_mean_ = None
        self.target_mean_ = None
        self.transform_ = None

    def fit(self, source, target_unlabelled):
        xs = np.asarray(source, dtype=float)
        xt = np.asarray(target_unlabelled, dtype=float)
        self.source_mean_ = xs.mean(axis=0)
        self.target_mean_ = xt.mean(axis=0)
        cs = np.cov(xs, rowvar=False) + self.regularization * np.eye(xs.shape[1])
        ct = np.cov(xt, rowvar=False) + self.regularization * np.eye(xt.shape[1])
        self.transform_ = fractional_matrix_power(cs, -0.5) @ fractional_matrix_power(ct, 0.5)
        self.transform_ = np.real_if_close(self.transform_).astype(float)
        return self

    def transform_source(self, source):
        if self.transform_ is None:
            raise RuntimeError("Call fit before transform_source.")
        return (np.asarray(source, dtype=float) - self.source_mean_) @ self.transform_ + self.target_mean_

def rbf_mmd(x, y, gamma=None):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    z = np.vstack([x, y])
    if gamma is None:
        distances = np.sum((z[:, None, :] - z[None, :, :]) ** 2, axis=2)
        positive = distances[distances > 0]
        gamma = 1.0 / (np.median(positive) + 1e-12) if len(positive) else 1.0
    def kernel(a, b):
        d = np.sum((a[:, None, :] - b[None, :, :]) ** 2, axis=2)
        return np.exp(-gamma * d)
    kxx = kernel(x, x)
    kyy = kernel(y, y)
    kxy = kernel(x, y)
    return float(kxx.mean() + kyy.mean() - 2 * kxy.mean())
