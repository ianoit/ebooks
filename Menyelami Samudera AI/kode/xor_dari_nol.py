"""Bab 7 - Neural network dari nol dengan NumPy (masalah XOR).
Jalankan: python xor_dari_nol.py
"""
import numpy as np
np.random.seed(0)

# ---------- Data ----------
X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=float)  # shape (4, 2)
y = np.array([[0], [1], [1], [0]], dtype=float)              # shape (4, 1)

# ---------- Inisialisasi bobot ----------
n_input, n_hidden, n_output = 2, 8, 1
W1 = np.random.randn(n_input, n_hidden) * 0.5
b1 = np.zeros((1, n_hidden))
W2 = np.random.randn(n_hidden, n_output) * 0.5
b2 = np.zeros((1, n_output))

def sigmoid(z):
    return 1 / (1 + np.exp(-z))

lr = 1.0
for epoch in range(5000):
    # ===== 1. FORWARD PASS =====
    z1 = X @ W1 + b1          # (4, 8)
    a1 = np.tanh(z1)          # aktivasi hidden layer
    z2 = a1 @ W2 + b2         # (4, 1)
    y_pred = sigmoid(z2)      # probabilitas output

    # ===== 2. LOSS (binary cross-entropy) =====
    eps = 1e-9
    loss = -np.mean(y * np.log(y_pred + eps) + (1 - y) * np.log(1 - y_pred + eps))

    # ===== 3. BACKWARD PASS (chain rule, dari belakang ke depan) =====
    n = X.shape[0]
    dz2 = (y_pred - y) / n              # gradien loss terhadap z2 (sigmoid + BCE)
    dW2 = a1.T @ dz2                    # (8, 1)
    db2 = dz2.sum(axis=0, keepdims=True)
    da1 = dz2 @ W2.T                    # sebarkan kesalahan ke hidden layer
    dz1 = da1 * (1 - a1 ** 2)           # turunan tanh = 1 - tanh²
    dW1 = X.T @ dz1                     # (2, 8)
    db1 = dz1.sum(axis=0, keepdims=True)

    # ===== 4. UPDATE BOBOT (gradient descent) =====
    W2 -= lr * dW2;  b2 -= lr * db2
    W1 -= lr * dW1;  b1 -= lr * db1

    if epoch % 1000 == 0:
        print(f"epoch {epoch:4d} | loss {loss:.4f}")

print("\nPrediksi akhir:")
print(np.round(y_pred, 3).ravel())   # mendekati [0, 1, 1, 0]
