import numpy as np
import matplotlib.pyplot as plt
from neural_network import NeuralNetwork
from data_loader import load_images, load_labels, one_hot
import os

os.makedirs('plots', exist_ok=True)

print("Loading MNIST data...")
X_train = load_images('data/train-images-idx3-ubyte.gz')
y_train_raw = load_labels('data/train-labels-idx1-ubyte.gz')
X_test = load_images('data/t10k-images-idx3-ubyte.gz')
y_test_raw = load_labels('data/t10k-labels-idx1-ubyte.gz')

y_train = one_hot(y_train_raw)
y_test = one_hot(y_test_raw)

print(f"Train: {X_train.shape}, Test: {X_test.shape}")

# Initialize network
nn = NeuralNetwork(input_size=784, hidden_size=128, output_size=10)

# Training hyperparameters
epochs = 20
batch_size = 64
learning_rate = 0.5
n_samples = X_train.shape[0]
n_batches = n_samples // batch_size

train_losses = []
train_accs = []
test_accs = []

print(f"\nTraining: {epochs} epochs, batch_size={batch_size}, lr={learning_rate}")
print("-" * 60)

for epoch in range(epochs):
    # Shuffle data each epoch
    perm = np.random.permutation(n_samples)
    X_shuffled = X_train[perm]
    y_shuffled = y_train[perm]

    epoch_loss = 0

    for i in range(n_batches):
        start = i * batch_size
        end = start + batch_size
        X_batch = X_shuffled[start:end]
        y_batch = y_shuffled[start:end]

        # Forward pass
        y_pred = nn.forward(X_batch)
        loss = nn.compute_loss(y_pred, y_batch)
        epoch_loss += loss

        # Backward pass + weight update
        nn.backward(X_batch, y_batch, learning_rate)

    avg_loss = epoch_loss / n_batches
    train_acc = nn.accuracy(X_train[:5000], y_train_raw[:5000])
    test_acc = nn.accuracy(X_test, y_test_raw)

    train_losses.append(avg_loss)
    train_accs.append(train_acc)
    test_accs.append(test_acc)

    print(f"Epoch {epoch+1:2d}/{epochs} | Loss: {avg_loss:.4f} | Train Acc: {train_acc:.4f} | Test Acc: {test_acc:.4f}")

print("-" * 60)
print(f"\nFinal Test Accuracy: {test_accs[-1]:.4f}")

# Save weights
np.savez('trained_weights.npz', W1=nn.W1, b1=nn.b1, W2=nn.W2, b2=nn.b2)
print("Weights saved!")

# Plot training curves
BG = '#1a1a2e'
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
fig.patch.set_facecolor(BG)

ax1.set_facecolor(BG)
ax1.plot(train_losses, color='#E8002D', linewidth=2)
ax1.set_title('Training Loss Over Time', color='white', fontsize=12, fontweight='bold')
ax1.set_xlabel('Epoch', color='white')
ax1.set_ylabel('Cross-Entropy Loss', color='white')
ax1.tick_params(colors='white')
ax1.spines[['top','right','left','bottom']].set_visible(False)
ax1.grid(alpha=0.15, color='white')

ax2.set_facecolor(BG)
ax2.plot(train_accs, color='#00D2BE', linewidth=2, label='Train Accuracy')
ax2.plot(test_accs, color='#FFD700', linewidth=2, label='Test Accuracy')
ax2.set_title('Accuracy Over Time', color='white', fontsize=12, fontweight='bold')
ax2.set_xlabel('Epoch', color='white')
ax2.set_ylabel('Accuracy', color='white')
ax2.tick_params(colors='white')
ax2.spines[['top','right','left','bottom']].set_visible(False)
ax2.grid(alpha=0.15, color='white')
ax2.legend(facecolor='#0f0f1a', labelcolor='white')

plt.tight_layout()
plt.savefig('plots/training_curves.png', dpi=150, bbox_inches='tight', facecolor=BG)
print("\nTraining curves saved!")
plt.show()