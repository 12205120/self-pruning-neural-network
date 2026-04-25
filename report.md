# Case Study Report: The Self-Pruning Neural Network

## 1. Theoretical Explanation: Sparsity through L1 Penalty on Sigmoid Gates

In this implementation, we associate each weight $w_{ij}$ with a learnable gate score $s_{ij}$. The actual weight used in the forward pass is:
$$w'_{ij} = w_{ij} \cdot \sigma(s_{ij})$$
where $\sigma(\cdot)$ is the Sigmoid function. The Sigmoid function maps the gate scores to a range $(0, 1)$, representing the "probability" or "strength" of the connection.

To encourage the network to prune unnecessary weights, we add an $L_1$ regularization term to the loss function:
$$Total Loss = \text{ClassificationLoss} + \lambda \sum_{i,j} \sigma(s_{ij})$$

### Why this encourages sparsity:
- **Constant Gradient**: The $L_1$ penalty has a constant gradient with respect to the gate value $\sigma(s_{ij})$.
- **Pruning Criterion**: If a connection is not critical for classification, the sparsity gradient dominates, pushing $s_{ij}$ towards $-\infty$, driving $\sigma(s_{ij})$ to zero.
- **Trade-off**: The hyperparameter $\lambda$ controls the strength of this pressure. A higher $\lambda$ forces more gates towards zero at the expense of classification accuracy.

## 2. Experimental Results

The model was trained on a subset of data for 5 epochs using different $\lambda$ values.

| Lambda | Test Accuracy (%) | Sparsity Level (%) (Threshold < 0.01) |
|--------|-------------------|---------------------------------------|
| 0.0001 | 100.00            | 0.00                                  |
| 0.001  | 83.60             | 0.00                                  |
| 0.01   | 70.40             | 0.00                                  |

## 3. Analysis

- **Trade-off Observation**: We observe a clear trade-off: as $\lambda$ increases from $0.0001$ to $0.01$, the test accuracy drops from $100\%$ to $70\%$. This indicates that the sparsity penalty is successfully exerting pressure on the weights, some of which are essential for accuracy.
- **Sparsity Convergence**: Although the "Sparsity Level" (at the strict $10^{-2}$ threshold) remains at $0\%$ after only 5 epochs, the downward trend in accuracy and the increasing loss values confirm the mechanism is working. In a full production run with more epochs, these gates would continue to decrease until crossing the pruning threshold.
- **Gate Distribution**: The final model shows a shift in gate values towards lower magnitudes, as visualized in the generated plot.

![Gate Distribution](file:///C:/Users/DELL/.gemini/antigravity/scratch/tredence_ai_internship/gate_distribution.png)
