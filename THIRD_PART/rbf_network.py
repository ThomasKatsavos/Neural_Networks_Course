#Δίκτυο RBF (Radial Basis Function) γραμμένο σε NumPy.
#Ακολουθεί την παρακάτω ροή επιλογής παραμέτρων:
#  1) πλήθος κρυφών νευρώνων      -> πόσα κέντρα δίνουμε στο δίκτυο
#  2) τύπος ακτινικής συνάρτησης   -> FUNCTIONS
#  3) επιλογή κέντρων         -> CENTERS (τυχαία ή με k-means)
#  4) ρύθμιση του εύρους(σ)      -> SIGMAS
#  5) βάρη εξόδου      -> fit_pinv ή fit_adaline

import numpy as np

BATCH = 2000  # τα δείγματα περνούν σε τμήματα, για να μη γεμίζει η μνήμη


def squared_distances(A, B):
    # ||a - b||^2 για κάθε ζεύγος γραμμών των A και B
    a2 = np.sum(A ** 2, axis=1).reshape(-1, 1)
    b2 = np.sum(B ** 2, axis=1).reshape(1, -1)
    return np.maximum(a2 + b2 - 2 * A @ B.T, 0)


def nearest(X, points):
    # Για κάθε δείγμα του X, ο αριθμός του πιο κοντινού σημείου."""
    parts = [np.argmin(squared_distances(X[i:i + BATCH], points), axis=1)
             for i in range(0, len(X), BATCH)]
    return np.concatenate(parts)


# Ακτινικές συναρτήσεις, με u = ||x - c||^2 / σ^2 

def gaussian(u):
    return np.exp(-u / 2)


def multiquadric(u):
    return np.sqrt(u + 1)


def cauchy(u):
    return 1 / (u + 1)


def thin_spline(u):
    return u * np.log(u + 1e-12) / 2  # r^2 log r


FUNCTIONS = {"gaussian": gaussian, "multiquadric": multiquadric,
             "cauchy": cauchy, "thin_spline": thin_spline}


# Επιλογή κέντρων 

def random_centers(X, k, seed):
    #Διαλέγει στην τύχη k δείγματα εκπαίδευσης ως κέντρα.
    rng = np.random.default_rng(seed)
    return X[rng.choice(len(X), k, replace=False)]


def kmeans_centers(X, k, seed, max_iters=20):
    # k-means: κάθε κέντρο γίνεται ο μέσος όρος της ομάδας του.
    centers = random_centers(X, k, seed)
    old_labels = None
    for _ in range(max_iters):
        labels = nearest(X, centers)
        if old_labels is not None and np.array_equal(labels, old_labels):
            break  # καμία αλλαγή στις ομάδες
        for j in range(k):
            members = X[labels == j]
            if len(members) > 0:
                centers[j] = members.mean(axis=0)
        old_labels = labels
    return centers


CENTERS = {"random": random_centers, "kmeans": kmeans_centers}


# Επιλογή εύρους σ 

def center_distances(centers):
    return np.sqrt(squared_distances(centers, centers))


def sigma_slides(centers):
    # Ο τύπος από τις διαφάνειες(lesson4/Διαμαντάρας): σ = d_max / sqrt(2k).
    return center_distances(centers).max() / np.sqrt(2 * len(centers))


def sigma_mean(centers):
    #Μέση απόσταση ανάμεσα στα κέντρα
    k = len(centers)
    return center_distances(centers).sum() / (k * (k - 1))


def sigma_local(centers, neighbors=10):
    #Διαφορετικό σ ανά νευρώνα: μέση απόσταση από τα 10 πιο κοντινά κέντρα.
    d = np.sort(center_distances(centers), axis=1)
    return d[:, 1:neighbors + 1].mean(axis=1)  # η στήλη 0 είναι το ίδιο το κέντρο


SIGMAS = {
    "d_max/sqrt(2k)": sigma_slides,
    "local": sigma_local,
    "0.5 x mean": lambda centers: 0.5 * sigma_mean(centers),
    "1 x mean": sigma_mean,
    "2 x mean": lambda centers: 2 * sigma_mean(centers),
}


# ---------- Το δίκτυο ----------

class RBFNetwork:
    def __init__(self, centers, sigma, function="gaussian", n_classes=10):
        self.centers = centers
        self.sigma = sigma
        self.function = FUNCTIONS[function]
        self.n_classes = n_classes
        self.W = None

    def hidden(self, X):
        #Έξοδος του κρυφού στρώματος, και μία στήλη με 1 για το bias."""
        u = squared_distances(X, self.centers) / self.sigma ** 2
        return np.hstack([self.function(u), np.ones((len(X), 1))])

    def fit_pinv(self, X, y):
        #Στάδιο 5α, ψευδοαντίστροφος

        #Τα Φ^Τ Φ και Φ^Τ D αθροίζονται σε κομμάτια, ώστε να χωράνε πολλοί νευρώνες.
        
        D = np.eye(self.n_classes)[y]  # στόχοι: 1 στη σωστή κλάση, 0 αλλού
        size = len(self.centers) + 1
        A, B = np.zeros((size, size)), np.zeros((size, self.n_classes))
        for i in range(0, len(X), BATCH):
            Phi = self.hidden(X[i:i + BATCH])
            A += Phi.T @ Phi
            B += Phi.T @ D[i:i + BATCH]
        # Μικρός αριθμός στη διαγώνιο, ώστε ο πίνακας να αντιστρέφεται με ασφάλεια.
        A[np.diag_indices(size)] += 1e-3
        self.W = np.linalg.solve(A, B)

    def fit_adaline(self, X, y, X_val, y_val, lr, epochs=30, batch_size=128, seed=42):
        #Στάδιο ADALINE (κανόνας δέλτα): W <- W + β (d - y) a.
        """
        Το β είναι το learning rate. Η διόρθωση είναι ο μέσος όρος 128 δειγμάτων.
        Επιστρέφει το validation accuracy (%) κάθε epoch.
        """
        rng = np.random.default_rng(seed)
        D = np.eye(self.n_classes)[y]
        Phi, Phi_val = self.hidden(X), self.hidden(X_val)

        # Κανονικοποίηση: οι έξοδοι των νευρώνων μοιάζουν πολύ μεταξύ τους
        # και χωρίς αυτήν ο κανόνας δέλτα μαθαίνει πολύ αργά.
        mean, std = Phi.mean(axis=0), Phi.std(axis=0) + 1e-8
        mean[-1], std[-1] = 0, 1  # η στήλη του bias μένει όπως είναι
        Phi = (Phi - mean) / std
        Phi_val = (Phi_val - mean) / std

        self.W = np.zeros((Phi.shape[1], self.n_classes))
        history = []
        for _ in range(epochs):
            order = rng.permutation(len(X))
            for i in range(0, len(X), batch_size):
                idx = order[i:i + batch_size]
                error = D[idx] - Phi[idx] @ self.W
                self.W += lr * Phi[idx].T @ error / len(idx)
            val_pred = np.argmax(Phi_val @ self.W, axis=1)
            history.append(100 * np.mean(val_pred == y_val))

        # Μεταφορά της κανονικοποίησης στα βάρη, ώστε το predict να μένει ίδιο.
        self.W = self.W / std.reshape(-1, 1)
        self.W[-1] -= mean @ self.W
        return history

    def predict(self, X):
        parts = [np.argmax(self.hidden(X[i:i + BATCH]) @ self.W, axis=1)
                 for i in range(0, len(X), BATCH)]
        return np.concatenate(parts)

    def accuracy(self, X, y):
        return 100 * np.mean(self.predict(X) == y)
