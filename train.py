import json
import os
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt

def train_model(model, X_train, y_train, epochs=50, lr=1e-3, batch_size=32, out_dir="outputs", seed=42):
    os.makedirs(out_dir, exist_ok=True)
    torch.manual_seed(seed)
    np.random.seed(seed)

    criterion = nn.BCEWithLogitsLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)

    X = torch.tensor(X_train, dtype=torch.float32)
    y = torch.tensor(y_train.values, dtype=torch.float32).view(-1, 1)

    n = X.shape[0]
    losses = []

    for epoch in range(1, epochs + 1):
        model.train()

        # mini-batch
        idx = torch.randperm(n)
        epoch_loss = 0.0
        for start in range(0, n, batch_size):
            batch_idx = idx[start:start+batch_size]
            xb = X[batch_idx]
            yb = y[batch_idx]

            logits = model(xb)
            loss = criterion(logits, yb)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            epoch_loss += loss.item() * len(batch_idx)

        epoch_loss /= n
        losses.append(epoch_loss)

        if epoch % 10 == 0 or epoch == 1:
            print(f"Epoch {epoch:>3}/{epochs}  loss={epoch_loss:.4f}")

    # plot loss curve
    plt.figure()
    plt.plot(losses)
    plt.xlabel("Epoch")
    plt.ylabel("BCEWithLogitsLoss")
    plt.title("Training Loss")
    plt.savefig(os.path.join(out_dir, "loss_curve.png"), dpi=200, bbox_inches="tight")
    plt.close()

    # save training metadata
    meta = {"epochs": epochs, "lr": lr, "batch_size": batch_size, "final_loss": float(losses[-1])}
    with open(os.path.join(out_dir, "train_meta.json"), "w") as f:
        json.dump(meta, f, indent=2)

    return model
