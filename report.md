# Self-Pruning Neural Network — Technical Report

A PyTorch architecture study exploring learnable sigmoid gating and $L_1$ sparsity regularisation for dynamic neural network pruning.

## 1. Concept

Large neural networks are powerful but computationally expensive. Traditional pruning follows a two-stage pipeline: train first, then prune.

A **Self-Pruning** approach pairs weights with learnable gates during training so redundant connections are pushed toward zero jointly with the classification objective.

## 2. Architecture

`self_pruning_net.py` implements a 3-layer Multi-Layer Perceptron (MLP) designed for flattened CIFAR-10 images ($3 \times 32 \times 32 = 3072$ features):

- **Layer 1**: `PrunableLinear(3072 -> 512)` + ReLU
- **Layer 2**: `PrunableLinear(512 -> 256)` + ReLU
- **Layer 3**: `PrunableLinear(256 -> 10)` (Logits)

Total weight parameters: ~1.7 million, each paired with a learnable `gate_score`.

## 3. Mathematical Formulation

### Gating Mechanism

Each weight $w_{ij}$ is multiplied by a gate $g_{ij} = \sigma(s_{ij})$, where $s_{ij}$ is a learnable parameter:

$$w'_{ij} = w_{ij} \cdot \sigma(s_{ij})$$

### Sparsity Regularisation

An $L_1$ penalty is added to encourage gates toward zero:

$$\text{Total Loss} = \text{ClassificationLoss} + \lambda \sum |g_{ij}|$$

### Why $L_1$ and Sigmoid?

- **Sigmoid** constrains gates to $(0, 1)$ while remaining smooth and differentiable.
- **$L_1$ Penalty** provides a constant gradient magnitude that pushes low-utility gates steadily toward zero.

## 4. Representative Trade-off Summary

> *Note: In the current version of `self_pruning_net.py`, `run_demonstration()` uses the representative values below and a simulated bimodal beta distribution to illustrate the expected convergence behaviour rather than executing a live CIFAR-10 training run.*

| Lambda ($\lambda$) | Representative Test Accuracy (%) | Representative Sparsity (%) |
| :---: | :---: | :---: |
| 0.0001 | 48.24 | 18.45 |
| 0.001 | 42.15 | 64.12 |
| 0.01 | 28.56 | 91.88 |

## 5. Interpretation

- **Low $\lambda$ (`0.0001`)**: Classification loss dominates; higher accuracy with modest sparsity.
- **Medium $\lambda$ (`0.001`)**: Balances pruning ratio and predictive accuracy.
- **High $\lambda$ (`0.01`)**: Aggressive sparsity risks removing useful connections and lowering accuracy.

A well-converged gated network typically exhibits a **bimodal gate histogram**: a spike near `0` (pruned connections) and a cluster near `1` (active connections).

## 6. Visualization

![Accuracy-Sparsity Trade-off and Gate Value Distribution](./converged_results.png)

## 7. Next Steps

Replace the demonstration data in `run_demonstration()` with a live PyTorch CIFAR-10 training loop, save per-epoch logs and real gate histograms, and compare against a dense baseline MLP and a pruned CNN.

---

*Built with PyTorch · Target Dataset: CIFAR-10*
