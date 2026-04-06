"""Linear algebra with pyscivex."""
import pyscivex as sv


def main():
    print("=== Linear Algebra ===\n")

    # 1. Matrix creation
    A = sv.Tensor([[2.0, 1.0, 1.0],
                    [4.0, 3.0, 3.0],
                    [8.0, 7.0, 9.0]])
    b = sv.Tensor([1.0, 1.0, 1.0])
    print(f"A: {A.shape()}")

    # 2. LU decomposition
    print("\n--- LU Decomposition ---")
    lu = sv.linalg.LU.decompose(A)
    print(f"  L shape: {lu.l().shape()}")
    print(f"  U shape: {lu.u().shape()}")

    # 3. QR decomposition
    print("\n--- QR Decomposition ---")
    qr = sv.linalg.QR.decompose(A)
    print(f"  Q shape: {qr.q().shape()}")
    print(f"  R shape: {qr.r().shape()}")

    # 4. SVD
    print("\n--- SVD ---")
    svd = sv.linalg.SVD.decompose(A)
    print(f"  U shape: {svd.u().shape()}")
    print(f"  Singular values: {svd.s().tolist()}")
    print(f"  Vt shape: {svd.vt().shape()}")

    # 5. Solve Ax = b
    print("\n--- Solve Ax = b ---")
    x = sv.linalg.solve(A, b)
    print(f"  Solution x: {x.tolist()}")

    # 6. Determinant and inverse
    print("\n--- Determinant & Inverse ---")
    det = sv.linalg.det(A)
    print(f"  det(A) = {det}")
    A_inv = sv.linalg.inv(A)
    print(f"  A^-1 shape: {A_inv.shape()}")

    # 7. Eigendecomposition (symmetric)
    print("\n--- Eigendecomposition ---")
    S = sv.Tensor([[4.0, 2.0], [2.0, 3.0]])
    eig = sv.linalg.Eig.decompose_symmetric(S)
    print(f"  Eigenvalues: {eig.eigenvalues()}")
    print(f"  Eigenvectors shape: {eig.eigenvectors().shape()}")


if __name__ == "__main__":
    main()
