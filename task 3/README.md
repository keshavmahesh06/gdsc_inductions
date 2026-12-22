# Task 3 – Scalar Autograd Engine from Scratch (Micrograd)

## 1. Project Overview

This project implements a scalar-valued automatic differentiation engine from scratch.

The main objective is to understand how reverse-mode automatic differentiation and backpropagation work internally by building a custom computational graph and a small neural network library using pure Python.

The project includes:
- A custom `Value` class for scalar operations and automatic differentiation.
- A computational graph that tracks mathematical operations.
- A manually implemented backpropagation algorithm using the chain rule.
- A neural network library consisting of `Neuron`, `Layer`, and `MLP` classes.
- A training loop that uses mini-batch gradient descent.
- Gradient verification by comparing the custom engine against PyTorch.

## 2. Dataset

The project uses a synthetically generated XOR binary classification dataset.

**Dataset details:**
- Number of samples: 500
- Number of features: 2
- Target: Binary classification (0 or 1)
- Train-test split: 80:20

The XOR dataset is generated using two randomly sampled input features between -1 and 1.

The classification rule is based on the product of the two features:
- If the product is positive, the class is 1.
- Otherwise, the class is 0.

This dataset is useful for testing neural networks because it is not linearly separable and requires the model to learn a nonlinear decision boundary.

## 3. Project Workflow

### Step 1: Building the Autograd Engine (`engine.py`)

Implemented a custom `Value` class that stores:
- Scalar data.
- Gradient values.
- Previous nodes in the computational graph.
- The operation performed.
- A backward function for gradient propagation.

Implemented mathematical operations including:
- Addition and subtraction.
- Multiplication and division.
- Power.
- Natural logarithm.
- Exponential.
- ReLU activation.

### Step 2: Implementing Backpropagation

Implemented the `backward()` method using topological sorting.

The algorithm:
1. Builds a topological ordering of the computational graph.
2. Initializes the output gradient to 1.
3. Traverses the graph in reverse order.
4. Applies the chain rule to propagate gradients to the input nodes.

### Step 3: Building the Neural Network (`nn.py`)

Implemented three classes:

- **Neuron:** Computes the weighted sum of inputs and applies ReLU activation when enabled.
- **Layer:** Groups multiple neurons into a single layer.
- **MLP:** Combines multiple layers to construct a multilayer perceptron.

The network architecture is:

`2 → 8 → 8 → 1`

ReLU is used in the hidden layers, while the final layer produces a logit that is converted into a probability using sigmoid.

### Step 4: Training the Model (`train.py`)

The model is trained using:
- Binary cross-entropy loss.
- Mini-batch gradient descent.
- Learning rate: 0.05.
- Number of epochs: 300.
- Batch size: 32.

The training process includes forward propagation, loss calculation, backpropagation, and parameter updates.

### Step 5: Gradient Verification (`test_gradients.py`)

A separate verification script compares the gradients calculated by the custom autograd engine with those calculated by PyTorch.

PyTorch is used only for gradient verification and not for building or training the neural network.

The output and gradients are compared to verify the correctness of the custom implementation.

### Step 6: Visualization

The following visualizations are generated:
- Training loss versus epochs.
- Training accuracy versus epochs.
- Learned XOR decision boundary.

These plots help evaluate the model's learning process and classification performance.

## 4. Technologies Used

- **Python:** Implementation of the autograd engine, neural network, and training loop.
- **Math:** Mathematical operations and activation functions.
- **Random:** Dataset generation, parameter initialization, and shuffling.
- **Matplotlib:** Training plots and decision boundary visualization.
- **PyTorch:** Used exclusively in a separate script for gradient verification.

The core autograd engine and neural network are implemented using pure Python without NumPy, PyTorch, or other machine learning libraries.

## 5. Result

The model successfully learned the nonlinear XOR classification pattern.

**Final training results:**

| Metric | Result |
|---|---:|
| Training Accuracy | 99.50% |
| Test Accuracy | 97.00% |
| Final Training Loss | 0.0309 |
| Epochs | 300 |
| Learning Rate | 0.05 |

**Gradient Verification:**

The custom autograd engine was compared against PyTorch.

| Verification | Result |
|---|---|
| Output matches | True |
| Gradient dx matches | True |
| Gradient dy matches | True |

All three comparisons passed, confirming that the custom engine produces matching outputs and gradients for the tested expression.

## 6. Conclusion

This project provided practical experience in understanding automatic differentiation and backpropagation by implementing them from scratch.

A scalar-valued autograd engine was successfully developed, followed by a neural network library built on top of it. The network learned the XOR classification problem with 97% test accuracy.

Gradient verification against PyTorch also confirmed the correctness of the implementation for the tested operations.

Overall, the project demonstrates how computational graphs, the chain rule, and gradient descent work together to train a neural network without relying on existing machine learning frameworks for the core implementation.

## 7. Coding Agent Declaration

ChatGPT was used as a coding assistant during this project for conceptual explanations, implementation guidance, debugging assistance, and code review.

The implementation was developed and tested as part of the project workflow. The core autograd engine, neural network, and training process were implemented using the assignment's pure Python requirements.