"""Neural network layers and forward pass with pyscivex."""
import pyscivex as sv

# Create a simple linear layer: 4 -> 8
linear1 = sv.nn.Linear(4, 8)
relu = sv.nn.ReLU()
linear2 = sv.nn.Linear(8, 3)

# Forward pass with Variable input
x = sv.nn.Variable(sv.Tensor([1.0, 2.0, 3.0, 4.0]).reshape([1, 4]))
print(f"Input: 1x4 tensor")

h = linear1.forward(x)
print(f"After Linear(4->8): done")

h = relu.forward(h)
print(f"After ReLU: done")

out = linear2.forward(h)
print(f"After Linear(8->3): done")

# Loss function (use module-level function)
target = sv.nn.Variable(sv.Tensor([1.0, 0.0, 0.0]).reshape([1, 3]))
loss = sv.nn.mse_loss(out, target)
print(f"\nMSE Loss: {loss}")

# Sequential model
model = sv.nn.Sequential([
    sv.nn.Linear(4, 8),
    sv.nn.ReLU(),
    sv.nn.Linear(8, 3),
])
x2 = sv.nn.Variable(sv.Tensor([1.0, 2.0, 3.0, 4.0]).reshape([1, 4]))
out2 = model.forward(x2)
print(f"Sequential output: done")
