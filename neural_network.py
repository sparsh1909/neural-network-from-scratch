import numpy as np

class NeuralNetwork:
    def __init__(self, input_size=784, hidden_size=128, output_size=10):
        # Weight initialization - He initialization for ReLU layers
        # Scaling by sqrt(2/n) prevents exploding/vanishing gradients
        self.W1 = np.random.randn(input_size, hidden_size) * np.sqrt(2. / input_size)
        self.b1 = np.zeros((1, hidden_size))
        self.W2 = np.random.randn(hidden_size, output_size) * np.sqrt(2. / hidden_size)
        self.b2 = np.zeros((1, output_size))

    def relu(self, Z):
        # ReLU: max(0, x) - introduces non-linearity, cheap to compute
        return np.maximum(0, Z)

    def relu_derivative(self, Z):
        # Derivative of ReLU: 1 where Z > 0, else 0
        return (Z > 0).astype(float)

    def softmax(self, Z):
        # Softmax converts raw scores into probabilities that sum to 1
        # Subtract max for numerical stability (prevents overflow)
        exp_Z = np.exp(Z - np.max(Z, axis=1, keepdims=True))
        return exp_Z / np.sum(exp_Z, axis=1, keepdims=True)

    def forward(self, X):
        # ── FORWARD PROPAGATION ──
        # Layer 1: Linear transform + ReLU
        self.Z1 = X @ self.W1 + self.b1          # (batch, 784) @ (784, 128) = (batch, 128)
        self.A1 = self.relu(self.Z1)              # Apply non-linearity

        # Layer 2: Linear transform + Softmax
        self.Z2 = self.A1 @ self.W2 + self.b2    # (batch, 128) @ (128, 10) = (batch, 10)
        self.A2 = self.softmax(self.Z2)           # Convert to probabilities

        return self.A2

    def compute_loss(self, y_pred, y_true):
        # Cross-entropy loss: measures how wrong our probability predictions are
        # Add small epsilon to avoid log(0)
        m = y_true.shape[0]
        epsilon = 1e-8
        loss = -np.sum(y_true * np.log(y_pred + epsilon)) / m
        return loss

    def backward(self, X, y_true, learning_rate=0.1):
        # ── BACKPROPAGATION (the chain rule, by hand) ──
        m = X.shape[0]

        # Gradient of loss w.r.t. Z2 (output layer pre-activation)
        # For softmax + cross-entropy, this elegant simplification holds:
        # dL/dZ2 = A2 - y_true
        dZ2 = self.A2 - y_true                          # (batch, 10)

        # Gradient w.r.t. W2 and b2
        dW2 = self.A1.T @ dZ2 / m                        # (128, batch) @ (batch, 10) = (128, 10)
        db2 = np.sum(dZ2, axis=0, keepdims=True) / m     # (1, 10)

        # Propagate gradient back to hidden layer
        dA1 = dZ2 @ self.W2.T                             # (batch, 10) @ (10, 128) = (batch, 128)
        dZ1 = dA1 * self.relu_derivative(self.Z1)          # Chain rule through ReLU

        # Gradient w.r.t. W1 and b1
        dW1 = X.T @ dZ1 / m                                # (784, batch) @ (batch, 128) = (784, 128)
        db1 = np.sum(dZ1, axis=0, keepdims=True) / m       # (1, 128)

        # ── GRADIENT DESCENT UPDATE ──
        self.W2 -= learning_rate * dW2
        self.b2 -= learning_rate * db2
        self.W1 -= learning_rate * dW1
        self.b1 -= learning_rate * db1

    def predict(self, X):
        probs = self.forward(X)
        return np.argmax(probs, axis=1)

    def accuracy(self, X, y_true_labels):
        preds = self.predict(X)
        return np.mean(preds == y_true_labels)