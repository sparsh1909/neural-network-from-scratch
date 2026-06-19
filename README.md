# Neural Network from Scratch

A fully functional neural network implemented using only NumPy - no PyTorch, no TensorFlow, no high-level ML libraries. Trained on the MNIST handwritten digit dataset, achieving **98.18% test accuracy**, validated against an identical PyTorch implementation (difference: 0.09 percentage points).

## Why this project?

Anyone can call `model.fit()`. This project proves understanding of what actually happens inside that call - every matrix multiplication, every derivative, every weight update is written by hand.

## Architecture

```
Input (784) -> Hidden Layer (128, ReLU) -> Output (10, Softmax)
```

- Input: 28x28 pixel images flattened to 784 values, normalized 0-1
- Hidden layer: 128 neurons with ReLU activation, He initialization
- Output: 10 neurons (one per digit 0-9) with Softmax activation
- Loss: Cross-entropy
- Optimizer: Mini-batch Stochastic Gradient Descent

## What is implemented from scratch

### Forward Propagation
```
Z1 = X @ W1 + b1       # Linear transform
A1 = ReLU(Z1)          # Non-linearity
Z2 = A1 @ W2 + b2      # Linear transform
A2 = Softmax(Z2)       # Probability distribution
```

### Backpropagation (chain rule by hand)
```
dZ2 = A2 - y_true                    # Softmax + cross-entropy gradient
dW2 = A1.T @ dZ2 / m
dZ1 = dZ2 @ W2.T * ReLU_derivative   # Chain rule through ReLU
dW1 = X.T @ dZ1 / m
```

### Weight Update
```
W -= learning_rate * dW
b -= learning_rate * db
```

## Results

| Metric | From-Scratch (NumPy) | PyTorch (identical architecture) |
|---|---|---|
| Test Accuracy | 98.18% | 98.27% |
| Difference | - | 0.09 percentage points |
| Epochs | 20 | 20 |
| Batch Size | 64 | 64 |
| Learning Rate | 0.5 | 0.5 |

The 0.09pp difference is within the noise of random weight initialization - not a bug. Loss curves track almost identically epoch by epoch, confirming mathematical correctness.

## Key observations

**Overfitting visible in training curves** - train accuracy reaches 100% by epoch 15 while test accuracy plateaus at 98.18%. This is expected for a simple MLP on MNIST without regularization. Fixes would include dropout, L2 weight decay, or early stopping - intentionally left out to keep the implementation minimal and readable.

**Training speed difference** - NumPy runs in pure Python loops while PyTorch uses vectorized C++ backend. This is why production systems use frameworks even when engineers understand the math underneath.

## Project structure

```
neural-network-from-scratch/
- neural_network.py       # Core implementation (forward, backward, update)
- train.py                # Training loop with mini-batch SGD
- data_loader.py          # MNIST download and preprocessing
- test_forward.py         # Forward pass shape and loss verification
- pytorch_comparison.py   # Identical architecture in PyTorch for validation
- plots/
  - training_curves.png   # Loss and accuracy over epochs
- trained_weights.npz     # Saved model weights
```

## How to run

```bash
git clone https://github.com/sparsh1909/neural-network-from-scratch.git
cd neural-network-from-scratch
pip install numpy matplotlib requests torch
python3 data_loader.py       # Download MNIST
python3 train.py             # Train from scratch
python3 pytorch_comparison.py  # Validate against PyTorch
```

## Interview talking points

- Implemented forward propagation as a sequence of matrix multiplications
- Derived and coded backpropagation using the chain rule - including the elegant softmax + cross-entropy gradient simplification (dL/dZ2 = A2 - y)
- Used He initialization (scale by sqrt(2/n)) to prevent vanishing/exploding gradients with ReLU
- Mini-batch SGD with data shuffling each epoch to reduce variance
- Validated implementation correctness by comparing against PyTorch autograd - 0.09pp difference confirms math is correct, not just empirically working