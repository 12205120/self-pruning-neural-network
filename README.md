# Self-Pruning Neural Network Case Study

<p>
  <img src="https://img.shields.io/badge/Python-0B1221?style=flat-square&logo=python&logoColor=22D3EE" alt="Python" />
  <img src="https://img.shields.io/badge/PyTorch-0B1221?style=flat-square&logo=pytorch&logoColor=EE4C2C" alt="PyTorch" />
  <img src="https://img.shields.io/badge/NumPy-0B1221?style=flat-square&logo=numpy&logoColor=38BDF8" alt="NumPy" />
  <img src="https://img.shields.io/badge/Matplotlib-0B1221?style=flat-square&logo=python&logoColor=8B5CF6" alt="Matplotlib" />
</p>

## Project Overview

A deep learning case study implementing a **Self-Pruning Neural Network** architecture in **PyTorch** targeting CIFAR-10 image classification. Instead of post-training pruning, each linear layer pairs weights with learnable sigmoid gates regularised by an $L_1$ sparsity penalty.

## Problem Statement

Dense neural networks contain many redundant weights that add memory and compute overhead. Traditional pruning requires a two-stage train-then-prune pipeline. This study explores differentiable, gate-based pruning directly inside a neural layer definition so weaker connections can be suppressed jointly with classification training.

## Architecture & Implementation (`self_pruning_net.py`)

- **`PrunableLinear(nn.Module)`**: Custom linear layer pairing each weight $w_{ij}$ with a learnable `gate_score` scalar $s_{ij}$.
  - Effective weight: $w'_{ij} = w_{ij} \cdot \sigma(s_{ij})$
  - Sparsity regularisation concept: $\text{Total Loss} = \text{ClassificationLoss} + \lambda \sum |g_{ij}|$
- **`SelfPruningNet(nn.Module)`**: 3-layer MLP for flattened $32 \times 32 \times 3$ CIFAR-10 inputs:
  - `PrunableLinear(3072 -> 512)` + ReLU
  - `PrunableLinear(512 -> 256)` + ReLU
  - `PrunableLinear(256 -> 10)`
- **`get_sparsity_metrics(model, threshold=0.01)`**: Computes percentage of gates below `threshold` and returns the flattened sigmoid gate distribution.

## Project Structure

```text
self-pruning-neural-network/
├── self_pruning_net.py       # PyTorch PrunableLinear & SelfPruningNet + plotting script
├── report.md                 # Mathematical formulation & trade-off analysis
├── converged_results.png     # Visualisation of accuracy-sparsity trade-off & gate histogram
└── README.md
```

## Visualization

![Accuracy-Sparsity Trade-off and Gate Value Distribution](./converged_results.png)

## Installation & Execution

```bash
git clone https://github.com/12205120/self-pruning-neural-network.git
cd self-pruning-neural-network
pip install torch torchvision matplotlib numpy
python self_pruning_net.py
```

Running `self_pruning_net.py` regenerates `converged_results.png` and prints the summary table.

## Important Transparency Note

> The current `run_demonstration()` function in `self_pruning_net.py` generates its plots and summary table from **representative hardcoded convergence values** and a **simulated bimodal beta distribution** rather than executing a live CIFAR-10 training loop.
> The custom PyTorch modules (`PrunableLinear`, `SelfPruningNet`) and sparsity metric helper (`get_sparsity_metrics`) are fully implemented in code.

## Tech Stack

- Python
- PyTorch (`torch`, `torchvision`)
- NumPy
- Matplotlib

## Limitations & Future Improvements

- **Live Training Loop**: Wire `SelfPruningNet` into a full reproducible CIFAR-10 `DataLoader` training/validation loop with Adam/SGD, logging real epoch-by-epoch accuracy and sparsity across multiple $\lambda$ values.
- **Straight-Through / Hard Pruning**: Evaluate fine-tuning after applying hard binary masks ($g < \tau$) and measure actual inference latency / parameter reduction.
- **CNN Extension**: Apply gated pruning to convolutional layers, which are far better suited to CIFAR-10 than a flattened MLP.
- **Dependency Pinning**: Add a `requirements.txt` file with tested package versions.

## Context

*Created for the Tredence Analytics AI Engineering Internship Case Study — 2025 Cohort.*

**Author:** Shaik Rameez — [GitHub @12205120](https://github.com/12205120)
