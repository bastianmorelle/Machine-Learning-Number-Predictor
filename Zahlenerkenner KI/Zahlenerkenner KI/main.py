import numpy as np
from sklearn.datasets import fetch_openml

np.random.seed(0)

print("Lade Daten ...")
X, y = fetch_openml("mnist_784", version=1, return_X_y=True, as_frame=False)
print("Fertig!")

X = X / 255
y = y.astype(int)

X_train = X[:60000]
X_test = X[60000:]
y_train = y[:60000]
y_test = y[60000:]

Y_train = np.eye(10)[y_train]

W1 = np.random.randn(784, 128) * 0.01
b1 = np.zeros(128)
W2 = np.random.randn(128, 10) * 0.01
b2 = np.zeros(10)

lernrate = 0.5
runden = 100


def softmax(Z):
    E = np.exp(Z)
    return E / np.sum(E, axis=1, keepdims=True)


def vorwaerts(X):
    Z1 = X @ W1 + b1
    A1 = np.maximum(0, Z1)
    Z2 = A1 @ W2 + b2
    A2 = softmax(Z2)
    return Z1, A1, Z2, A2


n = X_train.shape[0]

for runde in range(runden):
    Z1, A1, Z2, A2 = vorwaerts(X_train)

    fehler = -np.mean(np.sum(np.log(A2) * Y_train, axis=1))

    dZ2 = (A2 - Y_train) / n
    dW2 = A1.T @ dZ2
    db2 = np.sum(dZ2, axis=0)

    dA1 = dZ2 @ W2.T
    dZ1 = dA1 * (Z1 > 0)
    dW1 = X_train.T @ dZ1
    db1 = np.sum(dZ1, axis=0)

    W1 = W1 - lernrate * dW1
    b1 = b1 - lernrate * db1
    W2 = W2 - lernrate * dW2
    b2 = b2 - lernrate * db2

    if runde % 10 == 0:
        genauigkeit = np.mean(np.argmax(A2, axis=1) == y_train)
        print(f"Runde {runde}: Fehler {fehler:.3f}, Genauigkeit {genauigkeit:.1%}")

_, _, _, A2 = vorwaerts(X_test)
genauigkeit = np.mean(np.argmax(A2, axis=1) == y_test)
print(f"Test-Genauigkeit: {genauigkeit:.1%}")
