"""Πειράματα με δίκτυο RBF στο CIFAR-10.

Πείραμα 1: με λίγους νευρώνες(500), όλες οι επιλογές ανά παράμετρο:
           συνάρτηση, κέντρα, σ και τρόπος εκπαίδευσης της εξόδου.
Πείραμα 2: με την καλύτερη συνάρτηση και σ, όλο και περισσότεροι νευρώνες.
Τελικό:    το καλύτερο δίκτυο στο test, σε σύγκριση με 1-NN και NCC.

Όλες οι επιλογές γίνονται στο validation.
"""
import argparse
import json
import os
import time

import numpy as np

from baselines import nearest_centroid_predict, nearest_neighbor_predict
from data_utils import CLASSES, PCA, flatten, load_cifar10, split_train_val
from plots import (plot_adaline, plot_bars, plot_examples, plot_neurons,
                   plot_stages)
from rbf_network import CENTERS, FUNCTIONS, SIGMAS, RBFNetwork


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--data-root", default="./data")
    p.add_argument("--output-dir", default="results")
    p.add_argument("--stage-neurons", type=int, default=500,
                   help="Νευρώνες στο πείραμα 1.")
    p.add_argument("--neurons", type=int, nargs="+",
                   default=[100, 300, 1000, 3000, 10000],
                   help="Νευρώνες στο πείραμα 2.")
    p.add_argument("--lrs", type=float, nargs="+", default=[0.0001, 0.0005, 0.002],
                   help="Learning rates για το ADALINE.")
    p.add_argument("--epochs", type=int, default=30, help="Epochs για το ADALINE.")
    p.add_argument("--seeds", type=int, default=3,
                   help="Επαναλήψεις του τελικού δικτύου με άλλα κέντρα.")
    p.add_argument("--max-train", type=int, default=0,
                   help="Λιγότερες εικόνες για γρήγορη δοκιμή (0 = όλες).")
    return p.parse_args()


def load_data(args):
    images, labels, test_images, y_test = load_cifar10(args.data_root)
    if args.max_train > 0:
        images, labels = images[:args.max_train], labels[:args.max_train]
    train_images, y_train, val_images, y_val = split_train_val(images, labels)

    pca = PCA().fit(flatten(train_images))  # μόνο από το train
    print(f"train={len(y_train)} val={len(y_val)} test={len(y_test)}")
    print(f"PCA: {pca.k} συνιστώσες, {100 * pca.kept:.2f}% της διακύμανσης")
    return {"X_train": pca.transform(flatten(train_images)), "y_train": y_train,
            "X_val": pca.transform(flatten(val_images)), "y_val": y_val,
            "X_test": pca.transform(flatten(test_images)), "y_test": y_test,
            "test_images": test_images}


def make_centers(data, method, k, seed=42):
    """Επιστρέφει τα κέντρα και τον χρόνο που χρειάστηκαν."""
    start = time.perf_counter()
    centers = CENTERS[method](data["X_train"], k, seed)
    return centers, time.perf_counter() - start


def train_pinv(data, centers, function, sigma_rule):
    """Εκπαιδεύει ένα δίκτυο και επιστρέφει το δίκτυο και τις μετρήσεις του."""
    net = RBFNetwork(centers, SIGMAS[sigma_rule](centers), function)
    start = time.perf_counter()
    net.fit_pinv(data["X_train"], data["y_train"])
    seconds = time.perf_counter() - start
    return net, {"function": function, "sigma_rule": sigma_rule,
                 "neurons": len(centers),
                 "train_acc": net.accuracy(data["X_train"], data["y_train"]),
                 "val_acc": net.accuracy(data["X_val"], data["y_val"]),
                 "weights_time_s": seconds}


def experiment_stages(data, args):
    """Πείραμα 1: όλοι οι συνδυασμοί συνάρτησης, κέντρων και σ, και μετά ADALINE."""
    print(f"\nΠείραμα 1: στάδια εκπαίδευσης με {args.stage_neurons} νευρώνες")
    rows, best, best_net = [], None, None
    for method in CENTERS:
        centers, centers_time = make_centers(data, method, args.stage_neurons)
        for function in FUNCTIONS:
            for sigma_rule in SIGMAS:
                net, row = train_pinv(data, centers, function, sigma_rule)
                row.update(centers=method, centers_time_s=centers_time)
                rows.append(row)
                print(f"  {method:6s} {function:12s} {sigma_rule:14s} "
                      f"train={row['train_acc']:.2f}% val={row['val_acc']:.2f}%")
                if best is None or row["val_acc"] > best["val_acc"]:
                    best, best_net = row, net
    print(f"  Καλύτερο: {best['centers']}, {best['function']}, {best['sigma_rule']}")

    # Στάδιο 5: ίδιο δίκτυο, αλλά βάρη εξόδου με ADALINE αντί για ψευδοαντίστροφο.
    adaline = []
    for lr in args.lrs:
        net = RBFNetwork(best_net.centers, best_net.sigma, best["function"])
        start = time.perf_counter()
        history = net.fit_adaline(data["X_train"], data["y_train"],
                                  data["X_val"], data["y_val"], lr, args.epochs)
        seconds = time.perf_counter() - start
        adaline.append({"lr": lr, "weights_time_s": seconds, "history": history,
                        "train_acc": net.accuracy(data["X_train"], data["y_train"]),
                        "val_acc": history[-1]})
        print(f"  ADALINE lr={lr:<7g} train={adaline[-1]['train_acc']:.2f}% "
              f"val={history[-1]:.2f}% | {seconds:.1f}s "
              f"(ψευδοαντίστροφος {best['val_acc']:.2f}%, {best['weights_time_s']:.1f}s)")

    plot_stages(rows, os.path.join(args.output_dir, "stages.png"))
    plot_adaline(adaline, best["val_acc"], os.path.join(args.output_dir, "adaline.png"))
    return rows, adaline, best


def experiment_neurons(data, args, function, sigma_rule):
    """Πείραμα 2: αύξηση των νευρώνων, για τυχαία κέντρα και k-means."""
    print(f"\nΠείραμα 2: πλήθος νευρώνων ({function}, σ = {sigma_rule})")
    rows, best, best_net = [], None, None
    for k in args.neurons:
        for method in CENTERS:
            centers, centers_time = make_centers(data, method, k)
            net, row = train_pinv(data, centers, function, sigma_rule)
            row.update(centers=method, centers_time_s=centers_time)
            rows.append(row)
            print(f"  k={k:<6d} {method:6s} train={row['train_acc']:.2f}% "
                  f"val={row['val_acc']:.2f}% | κέντρα {centers_time:.1f}s, "
                  f"βάρη {row['weights_time_s']:.1f}s")
            if best is None or row["val_acc"] > best["val_acc"]:
                best, best_net = row, net
    plot_neurons(rows, os.path.join(args.output_dir, "neurons.png"))
    return rows, best, best_net


def final_test(data, args, best, best_net):
    """Το καλύτερο δίκτυο στο test, και σύγκριση με 1-NN και NCC."""
    print(f"\nΤελικό: {best['centers']}, k={best['neurons']}, στο test")
    X_train, y_train = data["X_train"], data["y_train"]
    pred = best_net.predict(data["X_test"])
    test_accs = [100 * np.mean(pred == data["y_test"])]
    for seed in range(43, 42 + args.seeds):  # ίδιες ρυθμίσεις, άλλα κέντρα
        centers, _ = make_centers(data, best["centers"], best["neurons"], seed)
        net, _ = train_pinv(data, centers, best["function"], best["sigma_rule"])
        test_accs.append(net.accuracy(data["X_test"], data["y_test"]))

    rows = [{"name": "RBF", "train_acc": best["train_acc"], "val_acc": best["val_acc"],
             "test_acc": np.mean(test_accs), "test_std": np.std(test_accs),
             "test_accs": test_accs,
             "time_s": best["centers_time_s"] + best["weights_time_s"]}]
    for name, predict in [("1-NN", nearest_neighbor_predict),
                          ("NCC", nearest_centroid_predict)]:
        accs = {}
        for part in ["train", "val", "test"]:
            start = time.perf_counter()
            part_pred = predict(X_train, y_train, data[f"X_{part}"])
            seconds = time.perf_counter() - start  # μένει ο χρόνος πρόβλεψης του test
            accs[f"{part}_acc"] = 100 * np.mean(part_pred == data[f"y_{part}"])
        rows.append({"name": name, **accs, "time_s": seconds})

    for r in rows:
        print(f"  {r['name']:5s} train={r['train_acc']:.2f}% val={r['val_acc']:.2f}% "
              f"test={r['test_acc']:.2f}% | {r['time_s']:.1f}s")
    print(f"  RBF σε {args.seeds} επαναλήψεις: "
          f"{np.mean(test_accs):.2f} ± {np.std(test_accs):.2f}%")

    plot_bars([r["name"] for r in rows], [r["test_acc"] for r in rows],
              "Test accuracy (%)", os.path.join(args.output_dir, "comparison.png"))
    plot_examples(data["test_images"], data["y_test"], pred, CLASSES,
                  os.path.join(args.output_dir, "examples.png"))
    return rows


def main():
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)
    summary = {"config": vars(args)}

    def save():
        with open(os.path.join(args.output_dir, "results.json"), "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2, ensure_ascii=False)

    data = load_data(args)

    # Αποθήκευση μετά από κάθε πείραμα, για να μη χαθεί τίποτα αν διακοπεί.
    stages, adaline, best_stage = experiment_stages(data, args)
    summary.update(stages=stages, adaline=adaline, best_stage=best_stage)
    save()

    neurons, best, best_net = experiment_neurons(
        data, args, best_stage["function"], best_stage["sigma_rule"])
    summary.update(neurons=neurons, best=best)
    save()

    summary["final"] = final_test(data, args, best, best_net)
    save()
    print(f"\nΑποτελέσματα στο: {args.output_dir}")


if __name__ == "__main__":
    main()
