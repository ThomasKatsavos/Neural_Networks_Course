# SVMs για τη 2η Εργασία

Υλοποίηση για την 2η εργασία των «Νευρωνικών Δικτύων - Βαθιάς Μάθησης».

## Τι περιέχει

- **`svm_smo.py`**: `BinarySVM` με simplified SMO και kernels linear / polynomial / RBF. Λογική `OneVsOneSVM` για multiclass.
- **`kernels.py`**: linear, polynomial, RBF kernels.
- **`data_utils.py`**: φόρτωση CIFAR-10 (χωρίς torchvision), stratified train/val split, scaling + PCA (≥90% variance, fit μόνο στο train).
- **`baselines.py`**: 1-NN, 3-NN, NCC.
- **`mlp_hinge.py`**: MLP με 1 κρυφό επίπεδο και multi-class Hinge loss (PyTorch), early stopping στο validation.
- **`plots.py`**: PCA curve, CV tuning chart, confusion matrix, bar chart, MLP curves, prediction grid.
- **`run_cifar10.py`**: κύριο pipeline για CIFAR-10 με 5-fold CV επιλογή υπερπαραμέτρων, τελικό SVM, baselines, MLP, γραφήματα.

## Εγκατάσταση Βιβλιοθηκών

```bash
pip install -r requirements.txt
```



## CIFAR-10 (Κύριο Πείραμα - Ολόκληρο Dataset)

Πρώτη εκτέλεση (κατεβάζει το CIFAR-10 στο `./data`). Με τις προεπιλογές (`--backend libsvm`, `--max-train 0`, `--max-test 0`, `--cv-samples 3000`) αξιοποιούνται **όλες οι 50.000 train** (45k train + 5k val) και **όλες οι 10.000 test εικόνες**:

```bash
cd second-demo
python -u run_cifar10.py --tune
```

Παραδείγματα:

```bash
# Πείραμα 1: Όλο το 50k/10k CIFAR-10 με LIBSVM
python -u run_cifar10.py --backend libsvm --tune --max-train 0 --max-test 0 --cv-samples 5000 --output-dir results_full_libsvm

# Πείραμα 2: Σύγκριση LIBSVM vs custom SMO στο ίδιο subset
python -u run_cifar10.py --backend libsvm --tune --max-train 5000 --max-test 0 --cv-samples 1000 --output-dir results_sub_libsvm

python -u run_cifar10.py --backend smo  --tune --max-train 5000 --max-test 0 --cv-samples 1000 --skip-mlp --output-dir results_sub_smo
```



Χρήσιμα flags:

- `--backend libsvm|smo`: `libsvm` (default, χρησιμοποιεί `sklearn.svm.SVC`, και `LinearSVC` σε One-vs-One για γραμμικό πυρήνα με πάνω από 5.000 δείγματα) ή `smo` (η custom Python υλοποίηση στο `svm_smo.py`, κατάλληλη για subsets).
- `--tune`: 5-fold CV grid search πάνω στο `CV_GRID` (`C`, `gamma`, `degree`) και αυτόματη επιλογή της καλύτερης ρύθμισης ανά kernel.
- `--max-train 0 --max-test 0`: όλα τα δεδομένα (50.000 train / 10.000 test, default).
- `--cv-samples 3000`: μέγεθος training subset για 5-fold CV (`0` = παράλειψη CV).
- `--cv-folds 5`: αριθμός folds.
- `--kernels linear,rbf,poly`: πολλαπλοί kernels στο ίδιο run.
- `--skip-mlp`: παράλειψη MLP (π.χ. αν δεν υπάρχει PyTorch).
- `--mlp-seeds 3`: επαναλήψεις MLP για mean ± std.

Το `run_cifar10.py` αποθηκεύει στον φάκελο του `--output-dir` (default `results_cifar10/`):
`results.json` (config, PCA, CV trials, best per kernel, τελικά αποτελέσματα), `pca_variance.png`, `cv_tuning.png`, `model_comparison.png`, `confusion_matrix.png`, `prediction_grid.png`, `mlp_history.png`.


