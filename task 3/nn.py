import random
import math

from engine import Value

class Neuron:

    def __init__(self, input_size, activation=True):
        self.w = [Value(random.uniform(-1.0, 1.0))
                  for _ in range(input_size)]
        self.b = Value(0.0)
        self.activation = activation

    def __call__(self, x):
        # Weighted sum: w1*x1 + w2*x2 + ... + b
        out = sum((wi * xi for wi, xi in zip(self.w, x)),self.b)

        if self.activation:
            out = out.relu()
        return out

    def parameters(self):
        return self.w + [self.b]

class Layer:
    def __init__(self, input_size, output_size, activation=True):
        self.neurons = [Neuron(input_size, activation)for _ in range(output_size)]

    def __call__(self, x):
        return [neuron(x) for neuron in self.neurons]

    def parameters(self):
        params = []

        for neuron in self.neurons:
            params.extend(neuron.parameters())
        return params


class MLP:

    def __init__(self, input_size, layer_sizes):
        self.layers = []

        sizes = [input_size] + layer_sizes

        for i in range(len(layer_sizes)):
            # Hidden layers use ReLU.
            # The final layer produces a logit.
            use_activation = i != len(layer_sizes) - 1

            self.layers.append(Layer(sizes[i],sizes[i + 1],activation=use_activation))

    def __call__(self, x):

        for layer in self.layers:
            x = layer(x)
        return x[0]

    def parameters(self):
        params = []

        for layer in self.layers:
            params.extend(layer.parameters())
        return params

def predict_probability(logit):
    """
    Sigmoid activation:
    Converts the final logit into a probability.
    sigmoid(z) = 1 / (1 + e^(-z))
    """
    
    return 1.0 / (1.0 + (-logit).exp())