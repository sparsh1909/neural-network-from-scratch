from neural_network import NeuralNetwork
from data_loader import load_images, load_labels, one_hot
import numpy as np

X_train = load_images('data/train-images-idx3-ubyte.gz')
y_train_raw = load_labels('data/train-labels-idx1-ubyte.gz')
y_train = one_hot(y_train_raw)

# Test on a small batch
nn = NeuralNetwork()
batch_X = X_train[:5]
batch_y = y_train[:5]

print("Input shape:", batch_X.shape)
output = nn.forward(batch_X)
print("Output shape:", output.shape)
print("\nOutput probabilities (should sum to 1 per row):")
print(output)
print("\nRow sums:", output.sum(axis=1))

loss = nn.compute_loss(output, batch_y)
print(f"\nInitial loss (should be around ln(10)=2.3 for random weights): {loss:.4f}")