
import torch
from engine import Value

# Custom autograd engine
x = Value(1.5)
y = Value(2.0)

z = ((x * y + x**2).relu() + y.log()) / 2
z.backward()

print("Custom Autograd Engine Results")
print("Output:", z.data)
print("Gradient dx:", x.grad)
print("Gradient dy:", y.grad)

# PyTorch autograd
xt = torch.tensor(1.5, requires_grad=True)
yt = torch.tensor(2.0, requires_grad=True)

zt = ((xt * yt + xt**2).relu() + torch.log(yt)) / 2
zt.backward()

print("\nPyTorch Autograd Results")
print("Output:", zt.item())
print("Gradient dx:", xt.grad.item())
print("Gradient dy:", yt.grad.item())

#  Compare gradients
print("\nGradient Comparison")
print("Output matches:", abs(z.data - zt.item()) < 1e-4)
print("dx matches:", abs(x.grad - xt.grad.item()) < 1e-4)
print("dy matches:", abs(y.grad - yt.grad.item()) < 1e-4)

