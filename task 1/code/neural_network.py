
import numpy as np


def sigmoid(Z):
    """Sigmoid activation function."""
    Z = np.clip(Z, -500, 500)
    return 1 / (1 + np.exp(-Z))


def relu(Z):
    """ReLU activation function."""
    return np.maximum(0, Z)


def initialize_parameters(input_size=4, hidden_size=16):
    """Initialize neural network parameters."""

    W1 = np.random.randn(input_size, hidden_size) * np.sqrt(2 / input_size)
    b1 = np.zeros((1, hidden_size))

    W2 = np.random.randn(hidden_size, 1) * np.sqrt(1 / hidden_size)
    b2 = np.zeros((1, 1))

    return W1, b1, W2, b2


def forward_propagation(X, W1, b1, W2, b2):
    """Perform forward propagation."""

    Z1 = np.dot(X, W1) + b1
    A1 = relu(Z1)

    Z2 = np.dot(A1, W2) + b2
    A2 = sigmoid(Z2)

    cache = {
        "Z1": Z1,
        "A1": A1,
        "Z2": Z2,
        "A2": A2
    }

    return A2, cache


def compute_loss(y_true, y_pred):
    """Calculate binary cross-entropy loss."""

    m = y_true.shape[0]
    epsilon = 1e-15

    y_pred = np.clip(y_pred, epsilon, 1 - epsilon)

    loss = -np.sum(
        y_true * np.log(y_pred)
        + (1 - y_true) * np.log(1 - y_pred)
    ) / m

    return loss


def backward_propagation(X, y, W2, cache):
    """Calculate gradients using backpropagation."""

    m = X.shape[0]

    Z1 = cache["Z1"]
    A1 = cache["A1"]
    A2 = cache["A2"]

    dZ2 = (A2 - y) / m
    dW2 = np.dot(A1.T, dZ2)
    db2 = np.sum(dZ2, axis=0, keepdims=True)

    dA1 = np.dot(dZ2, W2.T)
    dZ1 = dA1 * (Z1 > 0)

    dW1 = np.dot(X.T, dZ1)
    db1 = np.sum(dZ1, axis=0, keepdims=True)

    return dW1, db1, dW2, db2


def train_neural_network(X, y, epochs=5000, learning_rate=0.1):
    """Train the neural network using gradient descent."""

    W1, b1, W2, b2 = initialize_parameters(
        input_size=X.shape[1],
        hidden_size=16
    )

    loss_history = []

    for epoch in range(epochs):

        predictions, cache = forward_propagation(
            X, W1, b1, W2, b2
        )

        loss = compute_loss(y, predictions)
        loss_history.append(loss)

        dW1, db1, dW2, db2 = backward_propagation(
            X, y, W2, cache
        )

        W1 -= learning_rate * dW1
        b1 -= learning_rate * db1
        W2 -= learning_rate * dW2
        b2 -= learning_rate * db2

        if epoch % 500 == 0:
            print(f"Epoch {epoch}, Loss: {loss:.6f}")

    return W1, b1, W2, b2, loss_history
