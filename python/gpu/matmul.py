"""GPU Matmul — Matrix multiplication, reductions, and transpose on GPU."""
import pyscivex as sv

print("=== GPU Matrix Multiplication ===\n")

dev = sv.gpu.Device()
print(f"GPU: {dev.info()['name']}")

# 2x3 @ 3x2 matmul
a = sv.gpu.GpuTensor(dev, [1.0, 2.0, 3.0, 4.0, 5.0, 6.0], [2, 3])
b = sv.gpu.GpuTensor(dev, [7.0, 8.0, 9.0, 10.0, 11.0, 12.0], [3, 2])
c = sv.gpu.matmul(a, b)
result = c.to_list()
print(f"\nA [2x3] @ B [3x2] = {result}")
# Expected: [58, 64, 139, 154]

# Identity matmul
print("\n4x4 identity matmul:")
eye = [1.0 if i // 4 == i % 4 else 0.0 for i in range(16)]
identity = sv.gpu.GpuTensor(dev, eye, [4, 4])
m = sv.gpu.GpuTensor(dev, list(range(1, 17)), [4, 4])
mi = sv.gpu.matmul(m, identity)
print(f"M @ I = {mi.to_list()}")

# Reductions
print("\nReductions:")
data = sv.gpu.GpuTensor(dev, [1.0, 2.0, 3.0, 4.0, 5.0], [5])
print(f"sum([1..5]) = {sv.gpu.sum(data):.1f}")
print(f"mean([1..5]) = {sv.gpu.mean(data):.1f}")

# Transpose
print("\nTranspose:")
t = sv.gpu.GpuTensor(dev, [1.0, 2.0, 3.0, 4.0, 5.0, 6.0], [2, 3])
tt = sv.gpu.transpose(t)
print(f"[2x3] transposed shape: {tt.shape()}")
print(f"data: {tt.to_list()}")

print("\nDone!")
