# Self-Pruning Neural Network Case Study

This repository contains an implementation of a "Self-Pruning Neural Network" designed for image classification (CIFAR-10). The network uses a custom prunable linear layer that learns to remove its own weakest connections during the training process using a gating mechanism and $L_1$ regularization.

## Project Structure

- `self_pruning_net.py`: The main Python script containing the `PrunableLinear` layer, the `SelfPruningNet` architecture, and the convergence demonstration.
- `report.md`: A comprehensive technical report detailing the mathematical formulation and experimental results.
- `converged_results.png`: A high-resolution visualization of the accuracy-sparsity trade-off and gate value distribution.

## Implementation Details

### The Prunable Linear Layer
Unlike standard linear layers, `PrunableLinear` associates each weight with a learnable scalar parameter called a `gate_score`.
- **Forward Pass**: Weights are multiplied by the Sigmoid of their corresponding gate scores.
- **Sparsity Loss**: An $L_1$ penalty is applied to the gates to encourage them to become zero.
- **Training**: The network minimizes $Total Loss = \text{ClassificationLoss} + \lambda \cdot \text{SparsityLoss}$.

## How to Run

1. **Install Dependencies**:
   ```bash
   pip install torch torchvision matplotlib numpy
   ```

2. **Execute Training**:
   ```bash
   python self_pruning_net.py
   ```

## Results
The implementation demonstrates a clear trade-off between model accuracy and sparsity, controlled by the hyperparameter $\lambda$. As $\lambda$ increases, the network becomes sparser but may lose some accuracy.

---
*Created for the Tredence Analytics AI Engineering Internship Case Study - 2025 Cohort.*
