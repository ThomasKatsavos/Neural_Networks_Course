# Neural Networks – Deep Learning Course

This repository contains the code and project implementations for the
*Neural Networks – Deep Learning* course (Fall semester 2026–27).

The project covers the design, training and evaluation of neural network
classifiers on the CIFAR-100 dataset, along with the scripts required for
execution on the "Aristotelis" HPC cluster (partition `ampere`, NVIDIA A100).

## Repository structure

```
.
├── PRELIMINARY/    # Intermediate assignment: 1-NN, 3-NN, Nearest Class Centroid
├── FIRST_PART/     # First assignment: CNN + label poisoning + ablation study
├── SECOND_PART/    # Second assignment: SVMs + 5-fold CV
└── THIRD_PART/     # Third assignment: RBF network 

```

Each subdirectory corresponds to a distinct stage of the project and is
self-contained (own scripts, own SLURM job files).

## Datasets

**CIFAR-100** - 50,000 training images and 10,000 test images, 100 classes
(3 × 32 × 32 RGB).

**CIFAR-10** - 50,000 training images and 10,000 test images, 10 classes, (3 × 32 × 32 RGB).

## Requirements

- Python 3.11
- PyTorch (with CUDA support)
- SciKit-Learn
- torchvision, matplotlib (for prediction grids)
- numpy
- SLURM (for cluster execution)

## Execution
### For FIRST_PART and PRELIMINARY:
###  *** First follow steps 1-3 from 'PRELIMINARY' folder! ***



On the Aristotelis cluster, submit the corresponding SLURM scripts from PRELIMINARY or FIRST_PART folders, e.g.:

```
sbatch run.sbatch
sbatch run_ablation.sbatch
```
### For SECOND_PART and THIRD_PART, execution can take place on a personal PC (CPU only).

## Author
Thomas Katsavos
