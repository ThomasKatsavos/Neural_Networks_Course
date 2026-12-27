#From-scratch υλοποίηση SVM με SMO.

#Περιέχει:
#  - BinarySVM: soft-margin SVM με linear / polynomial / RBF kernel
#  - OneVsOneSVM: multiclass SVM με ψηφοφορία ένας-εναντίον-ενός

import numpy as np
from kernels import compute_kernel


class BinarySVM:
    def __init__(
        self,
        C=1.0,
        kernel="rbf",
        gamma="scale",
        degree=3,
        coef0=1.0,
        tol=1e-3,
        max_passes=15,
        max_epochs=250,
        random_state=42,
    ):
        self.C = float(C)
        self.kernel = kernel
        self.gamma = gamma
        self.degree = degree
        self.coef0 = coef0
        self.tol = tol
        self.max_passes = max_passes
        self.max_epochs = max_epochs
        self.random_state = random_state

    def _resolve_gamma(self, X):
        if self.gamma == "scale":
            var = float(np.var(X))
            return 1.0 / (X.shape[1] * var) if var > 0 else 1.0
        return float(self.gamma)

    def fit(self, X, y):
        #Εκπαίδευση σε δυαδικά labels y = {-1, +1}
        X = np.asarray(X, dtype=np.float32)
        y = np.asarray(y, dtype=np.float64)
        if not np.all(np.isin(y, [-1, 1])):
            raise ValueError("Το BinarySVM περιμένει labels -1 και +1.")

        n = X.shape[0]
        self.X_train_ = X
        self.y_train_ = y
        self.gamma_ = self._resolve_gamma(X)

        # Ο πίνακας πυρήνα υπολογίζεται μία φορά για την εκπαίδευση.
        K = compute_kernel(
            X, X, self.kernel, self.gamma_, self.degree, self.coef0
        ).astype(np.float64)

        alphas = np.zeros(n, dtype=np.float64)
        b = 0.0
        f = np.zeros(n, dtype=np.float64)  # τρέχουσα απόφαση για κάθε δείγμα

        rng = np.random.default_rng(self.random_state)
        passes = 0
        epochs = 0

        while n >= 2 and passes < self.max_passes and epochs < self.max_epochs:
            num_changed = 0
            epochs += 1

            for i in range(n):
                Ei = f[i] - y[i]
                # ΚΚΤ συνθήκη: αν παραβιάζεται, προσπαθούμε να βελτιώσουμε το i.
                if not (
                    (y[i] * Ei < -self.tol and alphas[i] < self.C)
                    or (y[i] * Ei > self.tol and alphas[i] > 0.0)
                ):
                    continue

                # 1η επιλογή (Platt heuristic): j με το μεγαλύτερο |Ei - Ej|.
                # 2η επιλογή (fallback): τυχαίο j != i αν η 1η δεν κάνει βήμα.
                j_heur = int(np.argmax(np.abs(Ei - (f - y))))
                j_rand = int(rng.integers(0, n - 1))
                if j_rand >= i:
                    j_rand += 1

                for j in (j_heur, j_rand):
                    if j == i:
                        continue

                    Ej = f[j] - y[j]
                    ai_old, aj_old = alphas[i], alphas[j]

                    # Όρια [L, H] ώστε τα alphas να μείνουν στο [0, C].
                    if y[i] != y[j]:
                        L = max(0.0, aj_old - ai_old)
                        H = min(self.C, self.C + aj_old - ai_old)
                    else:
                        L = max(0.0, ai_old + aj_old - self.C)
                        H = min(self.C, ai_old + aj_old)
                    if L >= H:
                        continue

                    eta = 2.0 * K[i, j] - K[i, i] - K[j, j]
                    if eta >= 0.0:
                        continue

                    aj_new = float(np.clip(aj_old - y[j] * (Ei - Ej) / eta, L, H))
                    if abs(aj_new - aj_old) < 1e-5:
                        continue

                    ai_new = ai_old + y[i] * y[j] * (aj_old - aj_new)

                    # Ενημέρωση bias b.
                    b_old = b
                    b1 = (
                        b_old
                        - Ei
                        - y[i] * (ai_new - ai_old) * K[i, i]
                        - y[j] * (aj_new - aj_old) * K[i, j]
                    )
                    b2 = (
                        b_old
                        - Ej
                        - y[i] * (ai_new - ai_old) * K[i, j]
                        - y[j] * (aj_new - aj_old) * K[j, j]
                    )
                    if 0.0 < ai_new < self.C:
                        b = b1
                    elif 0.0 < aj_new < self.C:
                        b = b2
                    else:
                        b = 0.5 * (b1 + b2)

                    alphas[i] = ai_new
                    alphas[j] = aj_new
                    f += (
                        y[i] * (ai_new - ai_old) * K[i]
                        + y[j] * (aj_new - aj_old) * K[j]
                        + (b - b_old)
                    )
                    num_changed += 1
                    break

            passes = 0 if num_changed > 0 else passes + 1

        # Τελικός υπολογισμός του b από τα alphas.
        # Τα δείγματα με 0 < alpha < C είναι πάνω στο margin: b = y - Σ alpha*y*K.
        r = y - K @ (alphas * y)
        free = (alphas > 1e-5) & (alphas < self.C - 1e-5)
        if np.any(free):
            b = float(r[free].mean())
        else:
            # Όλα τα alphas στα όρια 0 ή C: μέσο του επιτρεπτού διαστήματος για το b.
            low = ((alphas <= 1e-5) & (y > 0)) | ((alphas >= self.C - 1e-5) & (y < 0))
            if np.any(low) and np.any(~low):
                b = 0.5 * float(r[low].max() + r[~low].min())

        # Support vectors: όσα alphas > 0.
        sv = alphas > 1e-5
        self.alphas_ = alphas
        self.support_ = sv
        self.X_sv_ = X[sv]
        self.y_sv_ = y[sv]
        self.alpha_y_sv_ = alphas[sv] * y[sv]
        self.b_ = b
        self.n_epochs_ = epochs
        return self

    def decision_function(self, X):
        X = np.asarray(X, dtype=np.float32)
        if self.X_sv_.shape[0] == 0:
            return np.full(X.shape[0], self.b_, dtype=np.float64)
        K_sv = compute_kernel(
            X, self.X_sv_, self.kernel, self.gamma_, self.degree, self.coef0
        ).astype(np.float64)
        return K_sv @ self.alpha_y_sv_ + self.b_

    def predict(self, X):
        return np.where(self.decision_function(X) >= 0.0, 1, -1)


class OneVsOneSVM:
    #Multiclass SVM: εκπαιδεύει ένα δυαδικό SVM για κάθε ζεύγος κλάσεων

    def __init__(self, **svm_kwargs):
        self.svm_kwargs = svm_kwargs

    def fit(self, X, y):
        X = np.asarray(X, dtype=np.float32)
        y = np.asarray(y)
        self.classes_ = np.unique(y)
        self.models_ = {}
        self.support_idx_ = set()  # μοναδικά support vectors από όλα τα ζεύγη

        for a in range(len(self.classes_)):
            for b in range(a + 1, len(self.classes_)):
                ci, cj = self.classes_[a], self.classes_[b]
                mask = (y == ci) | (y == cj)
                X_pair = X[mask]
                y_pair = np.where(y[mask] == ci, 1, -1)

                model = BinarySVM(**self.svm_kwargs)
                model.fit(X_pair, y_pair)
                self.models_[(ci, cj)] = model
                self.support_idx_.update(np.where(mask)[0][model.support_])
        return self

    def predict(self, X):
        X = np.asarray(X, dtype=np.float32)
        votes = np.zeros((X.shape[0], len(self.classes_)), dtype=np.int64)
        index = {c: i for i, c in enumerate(self.classes_)}

        for (ci, cj), model in self.models_.items():
            preds = model.predict(X)
            votes[preds == 1, index[ci]] += 1
            votes[preds == -1, index[cj]] += 1

        return self.classes_[np.argmax(votes, axis=1)]

    def support_vector_count(self):
        # Κάθε δείγμα μετράει μία φορά, όπως στο LIBSVM.
        return len(self.support_idx_)
