"""GPU Basics — Device detection, tensor creation, and host↔device transfer."""
import pyscivex as sv

print("=== GPU Basics ===\n")

# Detect GPU device
dev = sv.gpu.Device()
info = dev.info()
print(f"GPU: {info['name']} ({info['backend']}, {info['device_type']})")
print(f"Backend: {sv.gpu.detect_backend()}")

# Create GPU tensor from data
data = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
t = sv.gpu.GpuTensor(dev, data, [2, 3])
print(f"\nGPU tensor:")
print(f"  shape: {t.shape()}")
print(f"  ndim:  {t.ndim()}")
print(f"  numel: {t.numel()}")
print(f"  data:  {t.to_list()}")

# Create zeros
z = sv.gpu.GpuTensor.zeros(dev, [3, 3])
print(f"\nZeros [3x3]: {z.to_list()}")

# Fill with constant
f = sv.gpu.fill(dev, [2, 4], 7.0)
print(f"Fill [2x4] with 7.0: {f.to_list()}")

print("\nDone!")
