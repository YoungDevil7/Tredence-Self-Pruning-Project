# Self-Pruning Neural Network for Adaptive Stock Decision Making

This repository contains a PyTorch implementation of a self-pruning neural network with learnable gates, inspired by real-world applications in finance and adaptive decision-making.

## Features
- **PrunableLinear Layer:** Each weight has a learnable gate, allowing the network to prune unnecessary connections during training.
- **Sparsity Regularization:** L1 penalty on gates encourages the model to suppress irrelevant features.
- **Gate Distribution Visualization:** Visualizes which connections are pruned or retained after training.
- **Real-World Application:** Demonstrates how self-pruning can be used for adaptive stock analysis and decision making.

## Files
- `self_pruning_nn.py`: Main code for the self-pruning neural network and experiments.
- `REPORT.md`: Detailed report including code explanation, results, and real-world application.

## How to Run
1. Install dependencies:
   ```bash
   pip install torch torchvision matplotlib numpy
   ```
2. Run the code:
   ```bash
   python self_pruning_nn.py
   ```
3. After training, view the generated gate distribution plots (e.g., `gate_distribution_lambda_0.01.png`).
4. Update the results section in `REPORT.md` with your actual sparsity values and plot images.

## Real-World Application
See the `REPORT.md` for a discussion on how self-pruning neural networks can be applied to adaptive stock decision making, helping models dynamically select relevant features in changing market regimes.

---

*Prepared for Tredence. Demonstrates both technical implementation and real-world application insight.*
