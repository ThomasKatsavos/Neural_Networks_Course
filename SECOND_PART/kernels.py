#Συναρτήσεις πυρήνων (kernels) για το SVM.
#Κάθε kernel παίρνει πίνακες X (N, D) και Y (M, D) και επιστρέφει
# πίνακα πυρήνα K (N, M).

import numpy as np


def linear_kernel(X, Y):
    return X @ Y.T


def polynomial_kernel(X, Y, degree=3, gamma=1.0, coef0=1.0):
    return (gamma * (X @ Y.T) + coef0) ** degree


def rbf_kernel(X, Y, gamma=1.0):
    # ||x - y||^2 = ||x||^2 + ||y||^2 - 2 * x.y
    X = np.asarray(X, dtype=np.float32)
    Y = np.asarray(Y, dtype=np.float32)
    x2 = np.sum(X * X, axis=1, keepdims=True)
    y2 = np.sum(Y * Y, axis=1, keepdims=True).T
    d2 = x2 + y2 - 2.0 * (X @ Y.T)
    np.maximum(d2, 0.0, out=d2)
    return np.exp(-gamma * d2).astype(np.float32)


def compute_kernel(X, Y, kernel="rbf", gamma=1.0, degree=3, coef0=1.0):
    if kernel == "linear":
        return linear_kernel(X, Y)
    if kernel == "poly" or kernel == "polynomial":
        return polynomial_kernel(X, Y, degree=degree, gamma=gamma, coef0=coef0)
    if kernel == "rbf":
        return rbf_kernel(X, Y, gamma=gamma)
    raise ValueError(f"Άγνωστος kernel: {kernel}. Διάλεξε μεταξύ linear, poly ή rbf.")
