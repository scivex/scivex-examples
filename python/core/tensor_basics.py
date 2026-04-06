"""Tensor basics with pyscivex."""
import pyscivex as sv


def main():
    print("=== Tensor Basics ===\n")

    # 1. Creation
    print("--- Creation ---")
    a = sv.Tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    print(f"  From list: shape={a.shape()}, ndim={a.ndim()}")

    z = sv.Tensor.zeros([3, 4])
    o = sv.Tensor.ones([2, 3])
    e = sv.Tensor.eye(3)
    r = sv.Tensor.arange(5)  # [0, 1, 2, 3, 4]
    l = sv.Tensor.linspace(0.0, 1.0, 5)
    print(f"  zeros: {z.shape()}, ones: {o.shape()}, eye: {e.shape()}")
    print(f"  arange(5): {r.tolist()}")
    print(f"  linspace: {l.tolist()}")

    # 2. Arithmetic
    print("\n--- Arithmetic ---")
    x = sv.Tensor([1.0, 2.0, 3.0, 4.0])
    y = sv.Tensor([10.0, 20.0, 30.0, 40.0])
    print(f"  x + y = {(x + y).tolist()}")
    print(f"  x * y = {(x * y).tolist()}")
    print(f"  x * 2 = {(x * 2.0).tolist()}")
    print(f"  x + 10 = {(x + 10.0).tolist()}")

    # 3. Reductions
    print("\n--- Reductions ---")
    print(f"  sum={x.sum()}, mean={x.mean()}, min={x.min()}, max={x.max()}")

    # 4. Math functions
    print("\n--- Math ---")
    t = sv.Tensor([0.0, 1.0, 2.0, 3.0])
    print(f"  sqrt: {t.sqrt().tolist()}")
    print(f"  exp:  {t.exp().tolist()}")
    print(f"  sin:  {t.sin().tolist()}")

    # 5. Reshape & transpose
    print("\n--- Reshape & Transpose ---")
    m = sv.Tensor.arange(12).reshape([3, 4])
    print(f"  3x4 matrix shape: {m.shape()}")
    mt = m.transpose()
    print(f"  Transposed shape: {mt.shape()}")
    f = m.flatten()
    print(f"  Flattened: numel={f.numel()}")


if __name__ == "__main__":
    main()
