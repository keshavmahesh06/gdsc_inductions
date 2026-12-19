# Task 1: Core AI from Scratch

## Project Overview

This project implements a two-layer neural network for binary classification using Python and NumPy, without using automatic differentiation or deep-learning frameworks.

The model is trained on the **Banknote Authentication dataset** from the UCI Machine Learning Repository to classify banknotes as authentic or forged.

## Dataset

- Dataset: Banknote Authentication
- Samples: 1,372
- Features: 4
- Classes: 2
- Training samples: 1,097
- Testing samples: 275

## Model Architecture

The neural network contains:

- Input layer: 4 features
- Hidden layer: 16 neurons with ReLU activation
- Output layer: 1 neuron with sigmoid activation

## Implementation

The following components were implemented from scratch using NumPy:

1. Parameter initialization
2. Forward propagation
3. Binary cross-entropy loss
4. Backpropagation
5. Gradient descent
6. Prediction and accuracy calculation

## Experiments

The model was trained for 5,000 epochs using three learning rates:

| Learning rate | Final training loss | Test accuracy |
|---|---:|---:|
| 0.001 | 0.280916 | 100% |
| 0.1 | 0.003280 | 100% |
| 10.0 | 0.000045 | 100% |

The learning-rate experiment showed that the learning rate significantly affects convergence speed and final training loss.

## Results

The neural network achieved 100% test accuracy on the selected train-test split.

Training and learning-rate comparison plots are available in the `results/` directory.

## Technologies Used

- Python
- NumPy
- Matplotlib
- scikit-learn (only for data splitting and preprocessing, if applicable)

## How to Run

1. Clone the repository.
2. Install the required dependencies.
3. Open `notebooks/task1.ipynb`.
4. Run all notebook cells.

## Notes

All neural-network computations, including forward propagation, loss calculation, backpropagation, gradient descent, and accuracy evaluation, were implemented manually using NumPy.