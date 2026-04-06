"""GPU Arithmetic — Element-wise ops, scalar ops, and activations on GPU."""
import pyscivex as sv

print("=== GPU Arithmetic ===\n")

dev = sv.gpu.Device()
print(f"GPU: {dev.info()['name']}")

a = sv.gpu.GpuTensor(dev, [1.0, 2.0, 3.0, 4.0], [2, 2])
b = sv.gpu.GpuTensor(dev, [5.0, 6.0, 7.0, 8.0], [2, 2])

# Element-wise
print(f"\na + b = {sv.gpu.add(a, b).to_list()}")
print(f"a - b = {sv.gpu.sub(a, b).to_list()}")
print(f"a * b = {sv.gpu.mul(a, b).to_list()}")
print(f"a / b = {sv.gpu.div(a, b).to_list()}")

# Scalar ops
print(f"\na + 10 = {sv.gpu.add_scalar(a, 10.0).to_list()}")
print(f"a * 3  = {sv.gpu.mul_scalar(a, 3.0).to_list()}")
print(f"a - 1  = {sv.gpu.sub_scalar(a, 1.0).to_list()}")

# Unary math
print(f"\nexp(a) = {sv.gpu.exp(a).to_list()}")
print(f"log(a) = {sv.gpu.log(a).to_list()}")
print(f"neg(a) = {sv.gpu.negate(a).to_list()}")

# Activations
x = sv.gpu.GpuTensor(dev, [-2.0, -1.0, 0.0, 1.0, 2.0], [5])
print(f"\nrelu(x)    = {sv.gpu.relu(x).to_list()}")
print(f"sigmoid(x) = {sv.gpu.sigmoid(x).to_list()}")
print(f"tanh(x)    = {sv.gpu.tanh(x).to_list()}")

# Reductions
data = sv.gpu.GpuTensor(dev, [1.0, 2.0, 3.0, 4.0, 5.0], [5])
print(f"\nsum([1..5]) = {sv.gpu.sum(data)}")
print(f"mean([1..5]) = {sv.gpu.mean(data)}")

print("\nDone!")
