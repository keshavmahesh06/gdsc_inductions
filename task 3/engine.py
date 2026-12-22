import math


class Value:
    """
    A scalar value in a computational graph.

    Each Value stores:
    - data: the numerical value
    - grad: derivative of the final output with respect to this value
    - _prev: the previous Values used to create it
    - _backward: the local backpropagation function
    """

    def __init__(self, data, _children=(), _op=""):
        self.data = float(data)
        self.grad = 0.0
        self._prev = set(_children)
        self._op = _op
        self._backward = lambda: None

    def __repr__(self):
        return f"Value(data={self.data:.4f}, grad={self.grad:.4f})"

    # Addition
    def __add__(self, other):
        other = other if isinstance(other, Value) else Value(other)

        out = Value(self.data + other.data,(self, other),"+")

        def _backward():
            self.grad += out.grad
            other.grad += out.grad

        out._backward = _backward
        return out

    def __radd__(self, other):
        return self + other

    # Negation
    def __neg__(self):
        return self * -1

    # Subtraction
    def __sub__(self, other):
        return self + (-other if isinstance(other, Value) else -other)

    def __rsub__(self, other):
        return (-self) + other

    # Multiplication
    def __mul__(self, other):
        other = other if isinstance(other, Value) else Value(other)
        out = Value(self.data * other.data,(self, other),"*")

        def _backward():
            self.grad += other.data * out.grad
            other.grad += self.data * out.grad

        out._backward = _backward
        return out

    def __rmul__(self, other):
        return self * other

    # Power with a numerical exponent
    def __pow__(self, exponent):
        out = Value(self.data ** exponent,(self,),f"**{exponent}")

        def _backward():
            self.grad += (exponent* self.data ** (exponent - 1)* out.grad)

        out._backward = _backward
        return out

    # Division
    def __truediv__(self, other):
        other = other if isinstance(other, Value) else Value(other)
        return self * (other ** -1)

    def __rtruediv__(self, other):
        return other * (self ** -1)

    # ReLU activation
    def relu(self):
        out = Value(max(0.0, self.data),(self,),"relu")

        def _backward():
            self.grad += ((1.0 if self.data > 0 else 0.0)* out.grad)

        out._backward = _backward
        return out

    # Natural logarithm
    def log(self):
        if self.data <= 0:
            raise ValueError("Logarithm input must be positive")

        out = Value( math.log(self.data),(self,), "log")

        def _backward():
            self.grad += (1.0 / self.data) * out.grad

        out._backward = _backward
        return out

    # Exponential
    def exp(self):
        out = Value( math.exp(self.data),(self,),"exp")

        def _backward():
            self.grad += out.data * out.grad

        out._backward = _backward
        return out


    # Reverse-mode automatic differentiation
    def backward(self):
        topo = []
        visited = set()

        def build_topological_order(node):
            if node not in visited:
                visited.add(node)

                for child in node._prev:
                    build_topological_order(child)

                topo.append(node)

        build_topological_order(self)

        # Derivative of output with respect to itself
        self.grad = 1.0

        # Apply chain rule in reverse topological order
        for node in reversed(topo):
            node._backward()
