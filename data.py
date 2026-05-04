# data.py
import os
import numpy as np
from PIL import Image

def load_data(data_dir="EuroSAT_RGB", img_size=64):
    categories = sorted(os.listdir(data_dir))
    print("Categories found:", categories)

    X, y = [], []

    for label, category in enumerate(categories):
        path = os.path.join(data_dir, category)
        print(f"Loading {category}...")

        for file in os.listdir(path):
            try:
                img = Image.open(os.path.join(path, file)).resize((img_size, img_size))
                img = np.array(img) / 255.0  # Normalize
                X.append(img)
                y.append(label)
            except:
                continue

    X = np.array(X)
    y = np.array(y)

    print(f"Loaded {len(X)} samples")

    # Shuffle data
    idx = np.random.permutation(len(X))
    X, y = X[idx], y[idx]

    # Split data into train, val, and test
    train_end = int(0.64 * len(X))
    val_end = int(0.80 * len(X))

    X_train, y_train = X[:train_end], y[:train_end]
    X_val, y_val = X[train_end:val_end], y[train_end:val_end]
    X_test, y_test = X[val_end:], y[val_end:]

    print(f"Train: {X_train.shape}, Val: {X_val.shape}, Test: {X_test.shape}")
    print(f"y_train: {y_train.shape}, y_val: {y_val.shape}, y_test: {y_test.shape}")

    return X_train, y_train, X_val, y_val, X_test, y_test