"""GPU Neural Net — Forward pass and optimizer on GPU tensors."""
import pyscivex as sv

print("=== GPU Neural Network Forward Pass ===\n")

dev = sv.gpu.Device()
print(f"GPU: {dev.info()['name']}\n")

# 2-layer NN: input(4) → hidden(3) → output(2), single sample

# Weights
w1 = sv.gpu.GpuTensor(dev, [
    0.5, -0.3, 0.8,
    -0.2, 0.7, 0.1,
    0.4, -0.6, 0.3,
    -0.1, 0.5, -0.4,
], [4, 3])
b1 = sv.gpu.GpuTensor(dev, [0.1, -0.1, 0.05], [1, 3])

w2 = sv.gpu.GpuTensor(dev, [0.6, -0.5, -0.3, 0.8, 0.4, 0.2], [3, 2])
b2 = sv.gpu.GpuTensor(dev, [0.0, 0.0], [1, 2])

# Input [1, 4]
x = sv.gpu.GpuTensor(dev, [1.0, 0.5, -1.0, 0.3], [1, 4])
print(f"Input: {x.to_list()}")

# Layer 1
z1 = sv.gpu.matmul(x, w1)      # [1, 3]
z1 = sv.gpu.add(z1, b1)        # [1, 3]
h = sv.gpu.relu(z1)
print(f"Hidden (relu): {h.to_list()}")

# Layer 2
z2 = sv.gpu.matmul(h, w2)      # [1, 2]
z2 = sv.gpu.add(z2, b2)        # [1, 2]
output = sv.gpu.sigmoid(z2)
out = output.to_list()
print(f"Output (sigmoid): [{out[0]:.4f}, {out[1]:.4f}]")

# Multiple inputs
print("\nBatch of forward passes:")
inputs = [
    [1.0, 0.0, 1.0, 0.0],
    [0.0, 1.0, 0.0, 1.0],
    [1.0, 1.0, 0.0, 0.0],
    [0.0, 0.0, 1.0, 1.0],
]
for i, inp in enumerate(inputs):
    xi = sv.gpu.GpuTensor(dev, inp, [1, 4])
    z = sv.gpu.add(sv.gpu.matmul(xi, w1), b1)
    h = sv.gpu.relu(z)
    z = sv.gpu.add(sv.gpu.matmul(h, w2), b2)
    out = sv.gpu.sigmoid(z).to_list()
    print(f"  input {i}: {inp} -> [{out[0]:.4f}, {out[1]:.4f}]")

# GPU Adam optimizer
print("\n--- GPU Adam Optimizer ---")
adam = sv.gpu.GpuAdam(dev, 2, 0.01)

# Fake gradients
gw1 = sv.gpu.GpuTensor(dev, [0.01] * 12, [4, 3])
gw2 = sv.gpu.GpuTensor(dev, [0.02] * 6, [3, 2])

before = w1.to_list()[:3]
print(f"W1[0:3] before: [{before[0]:.4f}, {before[1]:.4f}, {before[2]:.4f}]")

adam.step([w1, w2], [gw1, gw2])

after = w1.to_list()[:3]
print(f"W1[0:3] after:  [{after[0]:.4f}, {after[1]:.4f}, {after[2]:.4f}]")

print("\nDone!")
