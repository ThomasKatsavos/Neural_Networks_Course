# Ταξινομητές αναφοράς: 1-NN και NCC
import numpy as np

from rbf_network import nearest


def nearest_neighbor_predict(X_train, y_train, X):
    return y_train[nearest(X, X_train)]


def nearest_centroid_predict(X_train, y_train, X, n_classes=10):
    centroids = np.array([X_train[y_train == c].mean(axis=0) for c in range(n_classes)])
    return nearest(X, centroids)
