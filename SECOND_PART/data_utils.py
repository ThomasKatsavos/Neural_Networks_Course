#Φόρτωση δεδομένων, train/val split και PCA feature extraction
import os
import pickle
import tarfile
import urllib.request

import numpy as np
from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split

CIFAR10_URL = "https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz"


def _download_and_extract_cifar10(root):
    os.makedirs(root, exist_ok=True)
    folder = os.path.join(root, "cifar-10-batches-py")
    if os.path.isdir(folder):
        return folder

    archive = os.path.join(root, "cifar-10-python.tar.gz")
    if not os.path.isfile(archive):
        print(f"Λήψη CIFAR-10 από {CIFAR10_URL} ...")
        urllib.request.urlretrieve(CIFAR10_URL, archive)

    print("Αποσυμπίεση CIFAR-10 ...")
    with tarfile.open(archive, "r:gz") as tf:
        tf.extractall(root)
    return folder


def _load_batch(path):
    with open(path, "rb") as f:
        d = pickle.load(f, encoding="bytes")

    # Τα raw data είναι N x 3 x 32 x 32. Κρατάμε διάταξη HWC και flatten.
    X = d[b"data"].reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1).reshape(-1, 3072)
    y = np.array(d[b"labels"], dtype=np.int64)
    return X, y


def load_cifar10(root="./data"):
    #Επιστρέφει X_train, y_train, X_test, y_test (raw uint8, 3072 διαστάσεις)
    folder = _download_and_extract_cifar10(root)

    xs, ys = [], []
    for i in range(1, 6):
        X, y = _load_batch(os.path.join(folder, f"data_batch_{i}"))
        xs.append(X)
        ys.append(y)

    X_train = np.concatenate(xs, axis=0)
    y_train = np.concatenate(ys, axis=0)
    X_test, y_test = _load_batch(os.path.join(folder, "test_batch"))
    return X_train, y_train, X_test, y_test


def stratified_subsample(X, y, n, seed=42):
    if n is None or n <= 0 or n >= len(y):
        return X, y
    X_sub, _, y_sub, _ = train_test_split(
        X, y, train_size=n, stratify=y, random_state=seed
    )
    return X_sub, y_sub


def stratified_train_val_split(X, y, val_fraction=0.1, seed=42):
    X_tr, X_val, y_tr, y_val = train_test_split(
        X, y, test_size=val_fraction, stratify=y, random_state=seed
    )
    return X_tr, y_tr, X_val, y_val


class FeatureExtractor:
    #Scaling στο [0, 1] και PCA (λίγο περισσότερο από 90% της πληροφορίας)
    #Το fit γίνεται μόνο στα training δεδομένα. Το transform εφαρμόζει τον ίδιο μετασχηματισμό σε validation/test.


    def __init__(self, variance=0.90, scale=255.0, random_state=42):
        self.variance = float(variance)
        self.scale = float(scale)
        self.random_state = random_state

    def _scale(self, X):
        return np.asarray(X, dtype=np.float32) / self.scale

    def fit(self, X):
        Xs = self._scale(X)
        # Το PCA(n_components=0.90) διαλέγει αυτόματα το μικρότερο k με >=90% διακύμανση.
        pca = PCA(n_components=self.variance, svd_solver="full")
        pca.fit(Xs)

        self.pca_ = pca
        self.n_components_ = int(pca.n_components_)
        self.explained_variance_ = float(np.sum(pca.explained_variance_ratio_))
        self.explained_variance_ratio_ = pca.explained_variance_ratio_
        return self

    def transform(self, X):
        return self.pca_.transform(self._scale(X)).astype(np.float32)

    def fit_transform(self, X):
        return self.fit(X).transform(X)
