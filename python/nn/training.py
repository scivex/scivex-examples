"""Training Loop — Simple classification with a 2-layer MLP using pyscivex."""
import pyscivex as sv


def main():
    print("=== Neural Network Training ===\n")

    # --- Data: simple pattern ---
    print("--- Dataset ---")
    X_data = [
        [0.0, 0.0],
        [0.0, 1.0],
        [1.0, 0.0],
        [1.0, 1.0],
    ]
    y_data = [
        [0.0],
        [1.0],
        [1.0],
        [0.0],
    ]
    print(f"X: {X_data}")
    print(f"y: {[row[0] for row in y_data]}")
    print()

    # --- Build 2-Layer MLP ---
    print("--- Model Architecture ---")
    model = sv.nn.Sequential([
        sv.nn.Linear(2, 8),
        sv.nn.ReLU(),
        sv.nn.Linear(8, 1),
        sv.nn.Sigmoid(),
    ])
    print("Linear(2, 8) -> ReLU -> Linear(8, 1) -> Sigmoid")
    print(f"Parameters: {len(model.parameters())} groups")
    print()

    # --- Optimizer ---
    optimizer = sv.nn.Adam(model.parameters(), 0.05)

    # --- Training Loop ---
    print("--- Training ---")
    epochs = 500
    for epoch in range(epochs):
        X = sv.nn.Variable(sv.Tensor(X_data))
        y = sv.nn.Variable(sv.Tensor(y_data))

        y_pred = model.forward(X)
        loss = sv.nn.bce_loss(y_pred, y)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        if (epoch + 1) % 100 == 0:
            print(f"Epoch {epoch + 1:>4d}/{epochs}  Loss: {loss}")

    print()

    # --- Evaluation ---
    print("--- Evaluation ---")
    X_eval = sv.nn.Variable(sv.Tensor(X_data))
    y_pred = model.forward(X_eval)
    print(f"Predictions: {y_pred}")
    print("Done.")


if __name__ == "__main__":
    main()
