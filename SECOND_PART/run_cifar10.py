"""Κύριο script:
  1. Φορτώνει CIFAR-10 και χωρίζει train / validation / test.
  2. Κάνει scaling και PCA με fit μόνο στο train.
  3. Τρέχει 5-fold cross-validation (και κατ΄ επιλογή tuning σε C, gamma, degree).
  4. Εκπαιδεύει multiclass SVM (One-vs-One) για linear, rbf, poly kernels.
  5. Συγκρίνει με 1-NN, 3-NN, NCC και MLP (1 κρυφό επίπεδο, Hinge loss).
  6. Αποθηκεύει JSON αποτελέσματα και γραφήματα.

Παράδειγμα εκτέλεσης με παραμέτρους στο τερματικό:
  python run_cifar10.py --tune --max-train 2500 --max-test 1000 --cv-samples 500
"""
import argparse
import json
import os
import time

try:
    from mlp_hinge import train_mlp_hinge

    HAS_TORCH = True
except (ImportError, OSError):
    HAS_TORCH = False

import numpy as np
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import StratifiedKFold
from sklearn.multiclass import OneVsOneClassifier
from sklearn.svm import SVC, LinearSVC

from baselines import knn_accuracy, ncc_accuracy
from data_utils import (
    FeatureExtractor,
    load_cifar10,
    stratified_subsample,
    stratified_train_val_split,
)
from plots import (
    plot_confusion_matrix,
    plot_cv_tuning,
    plot_model_comparison,
    plot_pca_variance,
    plot_training_history,
    save_prediction_grid,
)
from svm_smo import OneVsOneSVM

CIFAR10_CLASSES = [
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck",
]

# Απλό πλέγμα υπερπαραμέτρων για όταν δίνεται --tune.
CV_GRID = {
    "linear": [{"C": c} for c in [0.01, 0.1, 1.0, 10.0]],
    "rbf": [
        {"C": c, "gamma": g}
        for c in [0.1, 1.0, 10.0]
        for g in ["scale", 0.01, 0.05]
    ],
    "poly": [
        {"C": c, "degree": d}
        for c in [0.1, 1.0, 10.0]
        for d in [2, 3]
    ],
}


def parse_args():
    p = argparse.ArgumentParser(description="SVM στο CIFAR-10")
    p.add_argument("--data-root", default="./data")
    p.add_argument("--output-dir", default="results_cifar10")
    p.add_argument("--max-train", type=int, default=0,
                   help="Μέγιστο πλήθος training εικόνων (0 = όλα τα 50000).")
    p.add_argument("--max-test", type=int, default=0,
                   help="Μέγιστο πλήθος test εικόνων (0 = όλα τα 10000).")
    p.add_argument("--val-fraction", type=float, default=0.10)
    p.add_argument("--variance", type=float, default=0.90)
    p.add_argument("--backend", choices=["libsvm", "smo"], default="libsvm",
                   help="libsvm (sklearn SVC/LinearSVC, γρήγορο για 50k) ή smo (custom Python).")
    p.add_argument("--kernels", default="linear,rbf,poly")
    p.add_argument("--C", type=float, default=1.0)
    p.add_argument("--gamma", default="scale")
    p.add_argument("--degree", type=int, default=3)
    p.add_argument("--coef0", type=float, default=1.0)
    p.add_argument("--tune", action="store_true",
                   help="Δοκιμάζει τις ρυθμίσεις του CV_GRID (C, gamma, degree) στο 5-fold CV.")
    p.add_argument("--cv-samples", type=int, default=3000,
                   help="Μέγεθος subset για CV (0 = παράλειψη CV).")
    p.add_argument("--cv-folds", type=int, default=5)
    p.add_argument("--skip-mlp", action="store_true")
    p.add_argument("--mlp-seeds", type=int, default=3)
    p.add_argument("--mlp-epochs", type=int, default=30)
    p.add_argument("--hidden-dim", type=int, default=128)
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def _build_svm(kernel, cfg, backend, seed, n_samples, n_features):
    # Δημιουργεί είτε το custom SMO είτε LIBSVM (SVC / LinearSVC)
    if backend == "smo":
        return OneVsOneSVM(
            C=cfg["C"],
            kernel=kernel,
            gamma=cfg["gamma"],
            degree=cfg["degree"],
            coef0=cfg["coef0"],
            random_state=seed,
        )
    if kernel == "linear" and n_samples > 5000:
        # LinearSVC (LIBLINEAR): πιο γρήγορο από το SVC σε πολλά δείγματα.
        # Μόνο του κάνει One-vs-Rest, οπότε το βάζουμε σε One-vs-One όπως τα υπόλοιπα.
        binary_svm = LinearSVC(
            C=cfg["C"],
            dual=(n_samples <= n_features),
            max_iter=5000,
            random_state=seed,
        )
        return OneVsOneClassifier(binary_svm)
    return SVC(
        C=cfg["C"],
        kernel="poly" if kernel == "polynomial" else kernel,
        gamma=cfg["gamma"],
        degree=cfg["degree"],
        coef0=cfg["coef0"],
        cache_size=1000,
        random_state=seed,
    )


def _count_support_vectors(model):
    if hasattr(model, "support_vector_count"):
        return model.support_vector_count()
    if hasattr(model, "n_support_"):
        return int(np.sum(model.n_support_))
    return None


def _get_kernel_configs(kernel, args):
    default_gamma = "scale" if args.gamma == "scale" else float(args.gamma)
    base = {
        "kernel": kernel,
        "C": args.C,
        "gamma": default_gamma,
        "degree": args.degree,
        "coef0": args.coef0,
    }
    if not args.tune or kernel not in CV_GRID:
        return [base]
    return [{**base, **override} for override in CV_GRID[kernel]]


def run_cv(X_raw, y_raw, kernels, args):
    #5-fold CV με PCA fit μέσα σε κάθε fold 
    if args.cv_samples <= 0:
        return [], {}

    X_cv, y_cv = stratified_subsample(X_raw, y_raw, args.cv_samples, seed=args.seed)
    skf = StratifiedKFold(n_splits=args.cv_folds, shuffle=True, random_state=args.seed)

    # Κάνουμε το PCA μία φορά ανά fold (μόνο στο fold-train).
    folds = []
    print(f"\nΠροετοιμασία {args.cv_folds}-fold CV (n={len(y_cv)}) ...")
    for fold, (tr_idx, va_idx) in enumerate(skf.split(X_cv, y_cv), start=1):
        extractor = FeatureExtractor(
            variance=args.variance, scale=255.0, random_state=args.seed + fold
        )
        X_tr = extractor.fit_transform(X_cv[tr_idx])
        X_va = extractor.transform(X_cv[va_idx])
        folds.append((fold, X_tr, y_cv[tr_idx], X_va, y_cv[va_idx]))

    cv_trials = []
    best_per_kernel = {}

    for kernel in kernels:
        for cfg in _get_kernel_configs(kernel, args):
            fold_accs = []
            fold_times = []

            for fold, X_tr, y_tr, X_va, y_va in folds:
                model = _build_svm(
                    kernel, cfg, args.backend, args.seed + fold,
                    len(y_raw), X_tr.shape[1],  # συνολικό μέγεθος: ίδιος solver με το τελικό μοντέλο
                )
                t0 = time.perf_counter()
                model.fit(X_tr, y_tr)
                fold_times.append(time.perf_counter() - t0)
                fold_accs.append(100.0 * float(np.mean(model.predict(X_va) == y_va)))

            trial = {
                **cfg,
                "mean_acc": float(np.mean(fold_accs)),
                "std_acc": float(np.std(fold_accs)),
                "fold_accs": [float(a) for a in fold_accs],
                "mean_time_s": float(np.mean(fold_times)),
            }
            cv_trials.append(trial)
            print(
                f"  [CV] {kernel:6s} C={cfg['C']:<5g} gamma={str(cfg['gamma']):<5s} "
                f"deg={cfg['degree']} => {trial['mean_acc']:5.2f}% ± {trial['std_acc']:4.2f}% "
                f"({trial['mean_time_s']:.2f}s/fold)"
            )

            if kernel not in best_per_kernel or trial["mean_acc"] > best_per_kernel[kernel]["mean_acc"]:
                best_per_kernel[kernel] = trial

    print("\nΚαλύτερες ρυθμίσεις ανά kernel (από CV):")
    for kernel, best in best_per_kernel.items():
        print(
            f"  {kernel:6s}: C={best['C']}, gamma={best['gamma']}, "
            f"deg={best['degree']} => CV={best['mean_acc']:.2f}%"
        )
    return cv_trials, best_per_kernel


def main():
    args = parse_args()
    kernels = [k.strip() for k in args.kernels.split(",") if k.strip()]
    os.makedirs(args.output_dir, exist_ok=True)
    np.random.seed(args.seed)

    print("Φόρτωση CIFAR-10 ...")
    X_train_all, y_train_all, X_test_raw, y_test_raw = load_cifar10(args.data_root)

    X_train_all, y_train_all = stratified_subsample(
        X_train_all, y_train_all, args.max_train, seed=args.seed
    )
    X_test_raw, y_test_raw = stratified_subsample(
        X_test_raw, y_test_raw, args.max_test, seed=args.seed
    )

    X_train_raw, y_train, X_val_raw, y_val = stratified_train_val_split(
        X_train_all, y_train_all, val_fraction=args.val_fraction, seed=args.seed
    )
    print(f"train={len(y_train)} | val={len(y_val)} | test={len(y_test_raw)}")

    # 5-fold CV μόνο στο train_all (ποτέ στο test set).
    cv_trials, best_per_kernel = run_cv(X_train_all, y_train_all, kernels, args)
    if cv_trials:
        plot_cv_tuning(cv_trials, os.path.join(args.output_dir, "cv_tuning.png"))

    # Τελικό PCA fit στο train split.
    extractor = FeatureExtractor(
        variance=args.variance, scale=255.0, random_state=args.seed
    )
    extractor.fit(X_train_raw)
    X_train = extractor.transform(X_train_raw)
    X_val = extractor.transform(X_val_raw)
    X_test = extractor.transform(X_test_raw)

    print(
        f"\nPCA: {extractor.n_components_} components "
        f"({extractor.explained_variance_ * 100:.2f}% variance)"
    )
    plot_pca_variance(extractor, os.path.join(args.output_dir, "pca_variance.png"))

    results = []
    best_svm_name = None
    best_svm_val = -1.0
    best_svm_pred = None

    for kernel in kernels:
        cfg = best_per_kernel.get(kernel, _get_kernel_configs(kernel, args)[0])
        print(
            f"\nΕκπαίδευση SVM [{args.backend}], kernel={kernel}, "
            f"C={cfg['C']}, gamma={cfg['gamma']}, deg={cfg['degree']} ..."
        )
        model = _build_svm(
            kernel, cfg, args.backend, args.seed,
            X_train.shape[0], X_train.shape[1],
        )
        t0 = time.perf_counter()
        model.fit(X_train, y_train)
        train_time = time.perf_counter() - t0

        train_acc = 100.0 * float(np.mean(model.predict(X_train) == y_train))
        val_acc = 100.0 * float(np.mean(model.predict(X_val) == y_val))
        test_pred = model.predict(X_test)
        test_acc = 100.0 * float(np.mean(test_pred == y_test_raw))
        sv_count = _count_support_vectors(model)

        label = f"SVM ({kernel}, C={cfg['C']})"
        results.append(
            {
                "name": label,
                "backend": args.backend,
                "kernel": kernel,
                "C": cfg["C"],
                "gamma": cfg["gamma"],
                "degree": cfg["degree"],
                "train_acc": train_acc,
                "val_acc": val_acc,
                "test_acc": test_acc,
                "time_s": float(train_time),
                "support_vectors": sv_count,
            }
        )
        print(
            f"  {label}: train={train_acc:.2f}% val={val_acc:.2f}% "
            f"test={test_acc:.2f}% | time={train_time:.2f}s | SV={sv_count}"
        )

        # Επιλογή για τα γραφήματα με βάση το validation, όχι το test.
        if val_acc > best_svm_val:
            best_svm_val = val_acc
            best_svm_name = label
            best_svm_pred = test_pred

    # Baselines στα ίδια PCA features
    print("\nBaselines ...")
    for k in [1, 3]:
        tr_acc, _ = knn_accuracy(X_train, y_train, X_train, y_train, k=k, n_classes=10)
        va_acc, _ = knn_accuracy(X_train, y_train, X_val, y_val, k=k, n_classes=10)
        te_acc, elapsed = knn_accuracy(X_train, y_train, X_test, y_test_raw, k=k, n_classes=10)
        results.append(
            {
                "name": f"{k}-NN",
                "train_acc": float(tr_acc),
                "val_acc": float(va_acc),
                "test_acc": float(te_acc),
                "time_s": float(elapsed),
            }
        )
        print(
            f"  {k}-NN: train={tr_acc:.2f}% val={va_acc:.2f}% "
            f"test={te_acc:.2f}% | eval_time={elapsed:.3f}s"
        )

    ncc_tr, _ = ncc_accuracy(X_train, y_train, X_train, y_train, n_classes=10)
    ncc_va, _ = ncc_accuracy(X_train, y_train, X_val, y_val, n_classes=10)
    ncc_te, elapsed = ncc_accuracy(X_train, y_train, X_test, y_test_raw, n_classes=10)
    results.append(
        {
            "name": "NCC",
            "train_acc": float(ncc_tr),
            "val_acc": float(ncc_va),
            "test_acc": float(ncc_te),
            "time_s": float(elapsed),
        }
    )
    print(
        f"  NCC: train={ncc_tr:.2f}% val={ncc_va:.2f}% "
        f"test={ncc_te:.2f}% | time={elapsed:.3f}s"
    )

    # MLP με ένα κρυφό επίπεδο + Hinge loss.
    if not args.skip_mlp:
        if HAS_TORCH:
            tr_accs, va_accs, te_accs, times, histories = [], [], [], [], []
            for s in range(args.mlp_seeds):
                print(f"\nMLP-Hinge seed {s + 1}/{args.mlp_seeds} ...")
                res = train_mlp_hinge(
                    X_train, y_train, X_val, y_val, X_test, y_test_raw,
                    hidden_dim=args.hidden_dim,
                    epochs=args.mlp_epochs,
                    lr=0.001,
                    batch_size=128,
                    seed=args.seed + s,
                    verbose=True,
                )
                tr_accs.append(res["train_acc"])
                va_accs.append(res["val_acc"])
                te_accs.append(res["test_acc"])
                times.append(res["time_s"])
                histories.append(res["history"])

            results.append(
                {
                    "name": "MLP-Hinge",
                    "train_acc": float(np.mean(tr_accs)),
                    "val_acc": float(np.mean(va_accs)),
                    "test_acc": float(np.mean(te_accs)),
                    "test_acc_std": float(np.std(te_accs)),
                    "time_s": float(np.mean(times)),
                }
            )
            print(
                f"MLP-Hinge ({args.mlp_seeds} seeds): train={np.mean(tr_accs):.2f}% "
                f"val={np.mean(va_accs):.2f}% test={np.mean(te_accs):.2f}% ± {np.std(te_accs):.2f}% "
                f"| time={np.mean(times):.2f}s"
            )
            plot_training_history(histories[0], os.path.join(args.output_dir, "mlp_history.png"))
        else:
            print("\nPyTorch δεν είναι εγκατεστημένο: παράλειψη MLP.")

    # Αποθήκευση αποτελεσμάτων.
    summary = {
        "config": vars(args),
        "pca_components": extractor.n_components_,
        "pca_explained_variance": extractor.explained_variance_,
        "cv_trials": cv_trials,
        "best_per_kernel": best_per_kernel,
        "results": results,
    }
    with open(os.path.join(args.output_dir, "results.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    plot_model_comparison(results, os.path.join(args.output_dir, "model_comparison.png"))

    if best_svm_pred is not None:
        cm = confusion_matrix(y_test_raw, best_svm_pred)
        plot_confusion_matrix(
            cm,
            CIFAR10_CLASSES,
            os.path.join(args.output_dir, "confusion_matrix.png"),
            title=f"Confusion matrix — {best_svm_name}",
        )
        save_prediction_grid(
            X_test_raw.reshape(-1, 32, 32, 3),
            y_test_raw,
            best_svm_pred,
            CIFAR10_CLASSES,
            os.path.join(args.output_dir, "prediction_grid.png"),
        )

    print(f"\nΑποτελέσματα και γραφήματα στο: {args.output_dir}")


if __name__ == "__main__":
    main()
