#Απλοί ταξινομητές για χρήση ως αναφορά/baseline: 1-NN, 3-NN και Nearest Class Centroid.
import time
import numpy as np


def _squared_distances(A, B):
    # Υπολογισμός ||a - b||^2 για όλα τα ζεύγη, με μορφή (len(A), len(B))
    A = np.asarray(A, dtype=np.float32)
    B = np.asarray(B, dtype=np.float32)
    a2 = np.sum(A * A, axis=1, keepdims=True)
    b2 = np.sum(B * B, axis=1, keepdims=True).T
    d2 = a2 + b2 - 2.0 * (A @ B.T)
    np.maximum(d2, 0.0, out=d2)
    return d2


def knn_accuracy(
    X_train, y_train, X_test, y_test, k=1, chunk_size=1000, n_classes=None
):
    #Υπολογίζει accuracy του k-NN με chunked αποστάσεις.
    X_train = np.asarray(X_train, dtype=np.float32)
    X_test = np.asarray(X_test, dtype=np.float32)
    y_train = np.asarray(y_train)
    y_test = np.asarray(y_test)
    if n_classes is None:
        n_classes = int(max(y_train.max(), y_test.max())) + 1

    start_time = time.perf_counter()
    correct = 0
    total = 0

    for start in range(0, len(X_test), chunk_size):
        xb = X_test[start : start + chunk_size]
        yb = y_test[start : start + chunk_size]
        d2 = _squared_distances(xb, X_train)

        if k == 1:
            preds = y_train[np.argmin(d2, axis=1)]
        else:
            # Παίρνουμε τα k μικρότερα (δεν χρειάζεται πλήρης ταξινόμηση).
            idx = np.argpartition(d2, kth=k - 1, axis=1)[:, :k]
            labels = y_train[idx]
            preds = np.array(
                [
                    int(np.bincount(row, minlength=n_classes).argmax())
                    for row in labels
                ]
            )

        correct += int(np.sum(preds == yb))
        total += len(yb)

    elapsed = time.perf_counter() - start_time
    return 100.0 * correct / total, elapsed


def ncc_accuracy(X_train, y_train, X_test, y_test, n_classes=None):
    # Υλοποίηση Nearest Class Centroid
    X_train = np.asarray(X_train, dtype=np.float32)
    X_test = np.asarray(X_test, dtype=np.float32)
    y_train = np.asarray(y_train)
    y_test = np.asarray(y_test)
    if n_classes is None:
        n_classes = int(max(y_train.max(), y_test.max())) + 1

    start_time = time.perf_counter()
    centroids = np.zeros((n_classes, X_train.shape[1]), dtype=np.float32)
    present = np.zeros(n_classes, dtype=bool)

    for c in range(n_classes):
        mask = y_train == c
        if np.any(mask):
            centroids[c] = X_train[mask].mean(axis=0)
            present[c] = True

    d2 = _squared_distances(X_test, centroids)
    d2[:, ~present] = np.inf
    preds = np.argmin(d2, axis=1)
    elapsed = time.perf_counter() - start_time
    acc = 100.0 * float(np.mean(preds == y_test))
    return acc, elapsed
