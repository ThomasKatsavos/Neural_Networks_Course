#Φόρτωση του CIFAR-10, διαχωρισμός train/validation και PCA.
import os
import pickle
import tarfile
import urllib.request

import numpy as np
from sklearn.model_selection import train_test_split

URL = "https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz"
CLASSES = ["airplane", "automobile", "bird", "cat", "deer",
           "dog", "frog", "horse", "ship", "truck"]


def download_cifar10(root):
    #Κατεβάζει το CIFAR-10 μόνο αν δεν υπάρχει ήδη.
    folder = os.path.join(root, "cifar-10-batches-py")
    if not os.path.isdir(folder):
        os.makedirs(root, exist_ok=True)
        archive = os.path.join(root, "cifar-10-python.tar.gz")
        print("Λήψη CIFAR-10 ...")
        urllib.request.urlretrieve(URL, archive)
        with tarfile.open(archive) as tar:
            tar.extractall(root)
    return folder


def load_batch(path):
    with open(path, "rb") as f:
        batch = pickle.load(f, encoding="bytes")
    # Από (N, 3, 32, 32) σε (N, 32, 32, 3), ώστε να σχεδιάζονται εύκολα οι εικόνες.
    images = batch[b"data"].reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1)
    return images, np.array(batch[b"labels"])


def load_cifar10(root):
    folder = download_cifar10(root)
    batches = [load_batch(os.path.join(folder, f"data_batch_{i}")) for i in range(1, 6)]
    X_train = np.concatenate([images for images, _ in batches])
    y_train = np.concatenate([labels for _, labels in batches])
    X_test, y_test = load_batch(os.path.join(folder, "test_batch"))
    return X_train, y_train, X_test, y_test


def split_train_val(X, y, val_fraction=0.1, seed=42):
    #Τυχαίος διαχωρισμός με ίδια αναλογία κλάσεων.
    X_tr, X_val, y_tr, y_val = train_test_split(
        X, y, test_size=val_fraction, stratify=y, random_state=seed
    )
    return X_tr, y_tr, X_val, y_val


def flatten(images):
    #Εικόνες -> flatten σε διανύσματα 3072 κανονικοποιημένων τιμών στο [0, 1]
    return images.reshape(len(images), -1).astype(np.float32) / 255


class PCA:
    #PCA με τα ιδιοδιανύσματα του πίνακα συνδιακύμανσης.

    def fit(self, X, variance=0.90):
        self.mean = X.mean(axis=0)
        Xc = X - self.mean
        cov = Xc.T @ Xc / len(X)
        values, vectors = np.linalg.eigh(cov)
        values, vectors = values[::-1], vectors[:, ::-1]  # από το μεγαλύτερο
        ratio = np.cumsum(values) / np.sum(values)
        # Το μικρότερο k που κρατά τουλάχιστον το ζητούμενο ποσοστό.
        self.k = int(np.argmax(ratio >= variance)) + 1
        self.kept = float(ratio[self.k - 1])
        # Το copy() βάζει τον πίνακα σε συνεχόμενη μνήμη (πολύ πιο γρήγορο transform)
        self.components = vectors[:, :self.k].copy()
        return self

    def transform(self, X):
        return ((X - self.mean) @ self.components).astype(np.float64)
