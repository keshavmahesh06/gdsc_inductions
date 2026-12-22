import random
import math
import matplotlib.pyplot as plt

from engine import Value
from nn import MLP, predict_probability

# Generate XOR dataset
def generate_dataset(n_samples=500, seed=42):

    rng = random.Random(seed)
    X = []
    y = []

    for _ in range(n_samples):
        x1 = rng.uniform(-1.0, 1.0)
        x2 = rng.uniform(-1.0, 1.0)

        # XOR classification
        label = 1 if x1 * x2 > 0 else 0

        X.append([x1, x2])
        y.append(label)

    return X, y

#  Train-test split
def train_test_split(X, y, test_ratio=0.2, seed=42):

    indices = list(range(len(X)))

    rng = random.Random(seed)
    rng.shuffle(indices)

    split = int(len(X) * (1 - test_ratio))

    train_indices = indices[:split]
    test_indices = indices[split:]

    X_train = [X[i] for i in train_indices]
    y_train = [y[i] for i in train_indices]
    X_test = [X[i] for i in test_indices]
    y_test = [y[i] for i in test_indices]

    return X_train, X_test, y_train, y_test


# Binary cross-entropy loss
def binary_cross_entropy(probability, target):

    loss = -(target * probability.log()
        +(1 - target) * (1 - probability).log()
    )
    return loss

# Calculate predictions
def get_probability(model, x):

    logit = model([Value(x[0]),Value(x[1])])
    probability = predict_probability(logit)
    return probability.data

def calculate_accuracy(model, X, y):
    correct = 0
    for features, target in zip(X, y):
        probability = get_probability(model, features)

        prediction = 1 if probability >= 0.5 else 0

        if prediction == target:
            correct += 1

    return correct / len(X) * 100



# Training
def train():
    # Generate dataset
    X, y = generate_dataset(n_samples=500)
    X_train, X_test, y_train, y_test = train_test_split(X, y)

    # Create neural network
    # 2 input features -> 8 neurons -> 8 neurons -> 1 output
    random.seed(42)
    model = MLP(input_size=2,layer_sizes=[8, 8, 1])
    parameters = model.parameters()

    learning_rate = 0.05
    epochs = 300
    batch_size = 32

    loss_history = []
    accuracy_history = []

    # Training loop
    for epoch in range(epochs):
        indices = list(range(len(X_train)))
        random.shuffle(indices)

        epoch_loss = 0.0

        for start in range(0, len(indices), batch_size):
            batch_indices = indices[start:start + batch_size]

            # Reset gradients
            for p in parameters:
                p.grad = 0.0

            batch_loss = Value(0.0)

            # Forward pass
            for i in batch_indices:
                features = X_train[i]
                target = y_train[i]

                logit = model([Value(features[0]),Value(features[1])])

                probability = predict_probability(logit)
                sample_loss = binary_cross_entropy(probability,target)
                batch_loss = batch_loss + sample_loss

            # Average batch loss
            batch_loss = batch_loss / len(batch_indices)

            # Backward pass
            batch_loss.backward()

            # Gradient descent update
            for p in parameters:
                p.data -= learning_rate * p.grad

            epoch_loss += batch_loss.data * len(batch_indices)

        epoch_loss /= len(X_train)

        train_accuracy = calculate_accuracy(model,X_train,y_train)

        loss_history.append(epoch_loss)
        accuracy_history.append(train_accuracy)

        if (epoch + 1) % 50 == 0:
            print(
                f"Epoch {epoch + 1:3d}/{epochs} | "
                f"Loss: {epoch_loss:.4f} | "
                f"Training Accuracy: {train_accuracy:.2f}%"
            )

    # Final evaluation
    test_accuracy = calculate_accuracy(model,X_test,y_test)

    print("\nTraining completed!")
    print(f"Training accuracy: {calculate_accuracy(model, X_train, y_train):.2f}%")
    print(f"Test accuracy: {test_accuracy:.2f}%")

    # Loss vs epochs plot
    plt.figure(figsize=(8, 5))

    plt.plot(loss_history)

    plt.xlabel("Epoch")
    plt.ylabel("Binary Cross-Entropy Loss")
    plt.title("Loss vs Epochs")

    plt.grid(True)
    plt.tight_layout()
    plt.savefig("loss_curve.png", dpi=300)
    plt.show()

    # Accuracy vs epochs plot
    plt.figure(figsize=(8, 5))

    plt.plot(accuracy_history)

    plt.xlabel("Epoch")
    plt.ylabel("Training Accuracy (%)")
    plt.title("Training Accuracy vs Epochs")

    plt.grid(True)
    plt.tight_layout()
    plt.savefig("accuracy_curve.png", dpi=300)
    plt.show()

    # Decision boundary

    plt.figure(figsize=(8, 6))

    # Draw a grid
    resolution = 80

    x_values = [-1.0 + 2.0 * i / (resolution - 1)for i in range(resolution)]
    y_values = [-1.0 + 2.0 * i / (resolution - 1)for i in range(resolution)]

    for x1 in x_values:
        for x2 in y_values:

            probability = get_probability(model,[x1, x2])

            if probability >= 0.5:
                plt.scatter(x1,x2,color="lightblue",s=5)
            else:
                plt.scatter(x1,x2,color="lightcoral",s=5)

    # Plot original data points
    for features, target in zip(X_test, y_test):

        plt.scatter(features[0],features[1],
            color="blue" if target == 1 else "red",
            edgecolors="black",
            s=35
        )

    plt.xlabel("Feature 1")
    plt.ylabel("Feature 2")
    plt.title("XOR Dataset - Learned Decision Boundary")

    plt.grid(True)
    plt.tight_layout()
    plt.savefig("decision_boundary.png", dpi=300)
    plt.show()

    return model


if __name__ == "__main__":
    model = train()
