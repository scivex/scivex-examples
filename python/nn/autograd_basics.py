"""Autograd Basics — Variables, forward pass, and loss with pyscivex."""
import pyscivex as sv


def main():
    print("=== Autograd Basics ===\n")

    # --- Linear Layer Forward ---
    print("--- Linear Layer ---")
    layer = sv.nn.Linear(4, 3)
    print(f"Linear layer: in_features=4, out_features=3")

    input_var = sv.nn.Variable(sv.Tensor([1.0, 2.0, 3.0, 4.0]).reshape([1, 4]))
    output = layer.forward(input_var)
    print(f"Input shape:  [1, 4]")
    print(f"Output: {output}")
    print()

    # --- ReLU Activation ---
    print("--- ReLU Activation ---")
    relu = sv.nn.ReLU()
    activated = relu.forward(output)
    print(f"After ReLU: {activated}")
    print()

    # --- MSE Loss ---
    print("--- MSE Loss ---")
    target = sv.nn.Variable(sv.Tensor([1.0, 0.0, 0.0]).reshape([1, 3]))
    loss = sv.nn.mse_loss(activated, target)
    print(f"MSE Loss: {loss}")
    print()

    # --- Sequential Model ---
    print("--- Sequential Model ---")
    model = sv.nn.Sequential([
        sv.nn.Linear(4, 8),
        sv.nn.ReLU(),
        sv.nn.Linear(8, 3),
    ])

    x = sv.nn.Variable(sv.Tensor([1.0, 2.0, 3.0, 4.0]).reshape([1, 4]))
    out = model.forward(x)
    print(f"Sequential output: {out}")

    # --- Loss through model ---
    target2 = sv.nn.Variable(sv.Tensor([1.0, 0.0, 0.0]).reshape([1, 3]))
    loss2 = sv.nn.mse_loss(out, target2)
    print(f"Sequential MSE Loss: {loss2}")


if __name__ == "__main__":
    main()
