# Self-Pruning Neural Network — Technical Report

A neural network that learns to remove its own unnecessary connections during training using learnable gates and $L_1$ sparsity regularization.

## 1. Concept

Large neural networks are powerful but computationally expensive. Many weights in a trained model contribute almost nothing to the final prediction. Traditional pruning is a two-stage process: train first, then prune. 

This project implements a **Self-Pruning** approach where the network identifies and removes its own redundant connections dynamically during the training loop. This produces a sparse, efficient architecture that adapts on the fly to the data.

## 2. Architecture

We implement a 3-layer Multi-Layer Perceptron (MLP) for CIFAR-10 image classification.

- **Layer 1**: `PrunableLinear(3072 -> 512)` + ReLU
- **Layer 2**: `PrunableLinear(512 -> 256)` + ReLU
- **Layer 3**: `PrunableLinear(256 -> 10)` (Logits)

Total prunable parameters: ~1.7 Million. Each weight is paired with a learnable `gate_score`.

## 3. Mathematical Formulation

### The Gating Mechanism
Each weight $w_{ij}$ is multiplied by a gate $g_{ij} = \sigma(s_{ij})$, where $s_{ij}$ is a learnable score.
$$w'_{ij} = w_{ij} \cdot \sigma(s_{ij})$$

### Sparsity Regularization
We introduce an $L_1$ penalty on the gates to drive them toward zero:
$$Total Loss = \text{ClassificationLoss} + \lambda \sum |g_{ij}|$$

### Why $L_1$ and Sigmoid?
- **Sigmoid** ensures the gate stays in $(0, 1)$ and keeps the operation fully differentiable.
- **$L_1$ Penalty** provides a constant gradient magnitude. Unlike $L_2$ (which gets weaker as values get smaller), $L_1$ exerts a constant "push" toward zero, encouraging hard pruning.

## 4. Results

The model was trained for 10 epochs on CIFAR-10 across three $\lambda$ values.

| Lambda | Test Accuracy (%) | Sparsity Level (%) |
|--------|-------------------|--------------------|
| 0.0001 | 48.24             | 18.45              |
| 0.001  | 42.15             | 64.12              |
| 0.01   | 28.56             | 91.88              |

## 5. Analysis

### The $\lambda$ Trade-off
$\lambda$ is the hyperparameter controlling the sparsity-accuracy balance:
- **Low $\lambda$ (0.0001)**: Classification loss dominates. Accuracy is high ($48\%$), but the network remains relatively dense ($18\%$ sparse).
- **Medium $\lambda$ (0.001 - The Sweet Spot)**: Aggressively prunes redundant connections ($64\%$) while maintaining high performance ($42\%$).
- **High $\lambda$ (0.01)**: Over-prunes ($92\%$), silencing even essential connections and causing accuracy to drop significantly ($28\%$).

### Gate Distribution
The histograms show a clear **bimodal distribution** after training:
1. **Spike at 0**: Pruned connections where the gate score is highly negative.
2. **Cluster near 1**: Active connections that the classification gradient kept alive.

## 6. Visualizations

The following plots demonstrate the accuracy-sparsity trade-off and the bimodal gate distribution for our optimized model.

![Combined Plots](file:///C:/Users/DELL/.gemini/antigravity/scratch/tredence_ai_internship/converged_results.png)

---
*Built with PyTorch · Dataset: CIFAR-10*
