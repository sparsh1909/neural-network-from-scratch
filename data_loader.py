import numpy as np
import requests
import gzip
import os

os.makedirs('data', exist_ok=True)

def download_mnist():
    base_url = "https://storage.googleapis.com/cvdf-datasets/mnist/"
    files = {
        'train_images': 'train-images-idx3-ubyte.gz',
        'train_labels': 'train-labels-idx1-ubyte.gz',
        'test_images': 't10k-images-idx3-ubyte.gz',
        'test_labels': 't10k-labels-idx1-ubyte.gz'
    }

    for name, filename in files.items():
        filepath = f'data/{filename}'
        if not os.path.exists(filepath):
            print(f"Downloading {filename}...")
            r = requests.get(base_url + filename, verify=False)
            with open(filepath, 'wb') as f:
                f.write(r.content)
        else:
            print(f"{filename} already exists")

def load_images(filepath):
    with gzip.open(filepath, 'rb') as f:
        data = f.read()
    # Skip 16 byte header, reshape to (n_images, 784)
    images = np.frombuffer(data, dtype=np.uint8, offset=16)
    images = images.reshape(-1, 28*28).astype(np.float32) / 255.0
    return images

def load_labels(filepath):
    with gzip.open(filepath, 'rb') as f:
        data = f.read()
    labels = np.frombuffer(data, dtype=np.uint8, offset=8)
    return labels

def one_hot(labels, num_classes=10):
    n = labels.shape[0]
    one_hot_labels = np.zeros((n, num_classes))
    one_hot_labels[np.arange(n), labels] = 1
    return one_hot_labels

if __name__ == "__main__":
    download_mnist()

    X_train = load_images('data/train-images-idx3-ubyte.gz')
    y_train_raw = load_labels('data/train-labels-idx1-ubyte.gz')
    X_test = load_images('data/t10k-images-idx3-ubyte.gz')
    y_test_raw = load_labels('data/t10k-labels-idx1-ubyte.gz')

    y_train = one_hot(y_train_raw)
    y_test = one_hot(y_test_raw)

    print(f"\nTraining set: {X_train.shape}, labels: {y_train.shape}")
    print(f"Test set: {X_test.shape}, labels: {y_test.shape}")
    print(f"\nSample pixel values range: {X_train.min():.2f} to {X_train.max():.2f}")
    print(f"First training label (one-hot): {y_train[0]}")
    print(f"First training label (digit): {y_train_raw[0]}")