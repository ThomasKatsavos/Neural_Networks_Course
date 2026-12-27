# Συναρτήσεις για γραφήματα και αποθήκευση εικόνων αποτελεσμάτων
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def plot_pca_variance(extractor, path):
    ratio = np.asarray(extractor.explained_variance_ratio_, dtype=float)
    cumulative = np.cumsum(ratio) * 100.0

    plt.figure(figsize=(6, 4))
    plt.plot(np.arange(1, len(cumulative) + 1), cumulative, marker="o", ms=3)
    plt.axhline(90.0, color="red", linestyle="--", label="90%")
    plt.axvline(extractor.n_components_, color="gray", linestyle=":", label=f"k={extractor.n_components_}")
    plt.xlabel("Αριθμός PCA components")
    plt.ylabel("Cumulative explained variance (%)")
    plt.title("PCA: διατηρούμενη πληροφορία")
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(path, dpi=120)
    plt.close()


def plot_model_comparison(results, path, title="Σύγκριση μοντέλων"):
    names = [r["name"] for r in results]
    accs = [r["test_acc"] for r in results]

    plt.figure(figsize=(max(6, len(names) * 1.1), 4))
    bars = plt.bar(names, accs)
    for bar, acc in zip(bars, accs):
        plt.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.5,
            f"{acc:.1f}%",
            ha="center",
            va="bottom",
            fontsize=8,
        )
    plt.ylabel("Test accuracy (%)")
    plt.title(title)
    plt.ylim(0, 100)
    plt.xticks(rotation=25, ha="right")
    plt.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(path, dpi=120)
    plt.close()


def plot_confusion_matrix(cm, class_names, path, title="Confusion matrix"):
    cm = np.asarray(cm)
    plt.figure(figsize=(7, 6))
    plt.imshow(cm, interpolation="nearest", cmap="Blues")
    plt.title(title)
    plt.colorbar()
    tick_marks = np.arange(len(class_names))
    plt.xticks(tick_marks, class_names, rotation=45, ha="right")
    plt.yticks(tick_marks, class_names)

    threshold = cm.max() / 2.0 if cm.size else 0.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            plt.text(
                j,
                i,
                str(int(cm[i, j])),
                ha="center",
                va="center",
                color="white" if cm[i, j] > threshold else "black",
                fontsize=8,
            )
    plt.xlabel("Προβλεπόμενη κλάση")
    plt.ylabel("Πραγματική κλάση")
    plt.tight_layout()
    plt.savefig(path, dpi=120)
    plt.close()


def plot_training_history(history, path):
    epochs = history["epoch"]
    plt.figure(figsize=(6, 4))
    plt.plot(epochs, history["train_acc"], marker="o", ms=3, label="train acc")
    plt.plot(epochs, history["val_acc"], marker="o", ms=3, label="val acc")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy (%)")
    plt.title("MLP με Hinge loss: πορεία εκπαίδευσης")
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(path, dpi=120)
    plt.close()


def save_prediction_grid(images, y_true, y_pred, class_names, path, n_correct=8, n_incorrect=8):
    """Αποθηκεύει grid με σωστές και λάθος προβλέψεις.

    images: N x H x W (grayscale) ή N x H x W x C (χρώμα).
    """
    images = np.asarray(images)
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    correct = np.where(y_true == y_pred)[0][:n_correct]
    wrong = np.where(y_true != y_pred)[0][:n_incorrect]
    selected = np.concatenate([correct, wrong])
    if len(selected) == 0:
        return

    cols = 4
    rows = int(np.ceil(len(selected) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 2.5, rows * 2.5))
    axes = np.array(axes).reshape(-1)

    for ax, idx in zip(axes, selected):
        img = images[idx]
        if img.ndim == 2:
            ax.imshow(img, cmap="gray")
        else:
            ax.imshow(img)
        color = "green" if y_true[idx] == y_pred[idx] else "red"
        ax.set_title(
            f"pred: {class_names[y_pred[idx]]}\ntrue: {class_names[y_true[idx]]}",
            color=color,
            fontsize=7,
        )
        ax.axis("off")

    for ax in axes[len(selected):]:
        ax.axis("off")

    plt.tight_layout()
    plt.savefig(path, dpi=120)
    plt.close()


def plot_cv_tuning(cv_trials, path):
    """Απλό bar chart με τα αποτελέσματα 5-fold CV για κάθε ρύθμιση."""
    if not cv_trials:
        return

    labels = []
    for t in cv_trials:
        if t["kernel"] == "linear":
            labels.append(f"linear (C={t['C']})")
        elif t["kernel"] == "rbf":
            labels.append(f"rbf (C={t['C']}, g={t['gamma']})")
        else:
            labels.append(f"poly (C={t['C']}, deg={t['degree']})")

    means = [t["mean_acc"] for t in cv_trials]
    stds = [t["std_acc"] for t in cv_trials]
    y = np.arange(len(labels))

    plt.figure(figsize=(8, max(3.5, 0.4 * len(labels))))
    plt.barh(y, means, xerr=stds, capsize=3)
    plt.yticks(y, labels, fontsize=8)
    plt.gca().invert_yaxis()
    plt.xlabel("Mean CV accuracy (%)")
    plt.title("5-fold Cross-Validation: σύγκριση παραμέτρων")
    plt.grid(axis="x", alpha=0.3)
    plt.tight_layout()
    plt.savefig(path, dpi=120)
    plt.close()
