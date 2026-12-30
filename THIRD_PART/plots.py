"""Γραφήματα για την αναφορά."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def save(path):
    plt.tight_layout()
    plt.savefig(path, dpi=120)
    plt.close()


def plot_stages(rows, path):
    """Πίνακας με χρώματα: συνάρτηση και κέντρα στις γραμμές, σ στις στήλες."""
    names = list(dict.fromkeys(f"{r['function']} / {r['centers']}" for r in rows))
    sigmas = list(dict.fromkeys(r["sigma_rule"] for r in rows))
    grid = np.array([r["val_acc"] for r in rows]).reshape(len(names), len(sigmas))
    plt.figure(figsize=(8, 5))
    plt.imshow(grid, cmap="Blues", aspect="auto", vmin=0, vmax=1.5 * grid.max())
    for i in range(len(names)):
        for j in range(len(sigmas)):
            plt.text(j, i, f"{grid[i, j]:.1f}", ha="center", va="center")
    plt.xticks(range(len(sigmas)), sigmas)
    plt.yticks(range(len(names)), names)
    plt.xlabel("Εύρος σ")
    plt.title("Validation accuracy (%)")
    save(path)


def plot_neurons(rows, path):
    """Validation (συνεχής) και train (διακεκομμένη) ως προς το πλήθος νευρώνων."""
    plt.figure(figsize=(6, 4))
    for method, color in [("random", "tab:blue"), ("kmeans", "tab:orange")]:
        part = [r for r in rows if r["centers"] == method]
        k = [r["neurons"] for r in part]
        plt.plot(k, [r["val_acc"] for r in part], marker="o", color=color,
                 label=f"{method}, validation")
        plt.plot(k, [r["train_acc"] for r in part], linestyle="--", color=color,
                 label=f"{method}, train")
    plt.xscale("log")
    plt.xticks(k, k)
    plt.minorticks_off()
    plt.xlabel("Κρυφοί νευρώνες (λογαριθμική κλίμακα)")
    plt.ylabel("Accuracy (%)")
    plt.grid(alpha=0.3)
    plt.legend()
    save(path)


def plot_bars(names, values, ylabel, path):
    plt.figure(figsize=(7, 4))
    bars = plt.bar(names, values)
    plt.bar_label(bars, fmt="%.1f")
    plt.margins(y=0.1)
    plt.ylabel(ylabel)
    plt.xticks(rotation=20, ha="right")
    save(path)


def plot_adaline(rows, pinv_acc, path):
    """Validation accuracy ανά epoch για κάθε learning rate."""
    plt.figure(figsize=(6, 4))
    for r in rows:
        plt.plot(range(1, len(r["history"]) + 1), r["history"], label=f"ADALINE, lr={r['lr']}")
    plt.axhline(pinv_acc, color="black", linestyle="--", label="ψευδοαντίστροφος")
    plt.xlabel("Epoch")
    plt.ylabel("Validation accuracy (%)")
    plt.grid(alpha=0.3)
    plt.legend(loc="lower right")
    save(path)


def plot_examples(images, y_true, y_pred, classes, path):
    """Οι πρώτες 8 σωστές (πράσινο) και 8 λάθος (κόκκινο) προβλέψεις."""
    correct = np.where(y_true == y_pred)[0][:8]
    wrong = np.where(y_true != y_pred)[0][:8]
    fig, axes = plt.subplots(4, 4, figsize=(9, 10))
    for ax in axes.flat:
        ax.axis("off")
    for ax, i in zip(axes.flat, np.concatenate([correct, wrong])):
        ax.imshow(images[i])
        color = "green" if y_true[i] == y_pred[i] else "red"
        ax.set_title(f"pred: {classes[y_pred[i]]}\ntrue: {classes[y_true[i]]}",
                     color=color, fontsize=8)
    save(path)
