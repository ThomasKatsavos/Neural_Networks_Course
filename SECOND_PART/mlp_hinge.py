#MLP με ένα κρυφό επίπεδο και Hinge loss (PyTorch)

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
import time
import numpy as np



class MLPHinge(nn.Module):
    def __init__(self, input_dim, hidden_dim, num_classes):
        super().__init__()
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, num_classes)

    def forward(self, x):
        x = torch.relu(self.fc1(x))
        return self.fc2(x)


def multiclass_hinge_loss(logits, targets):
    """Multi-class hinge (Crammer-Singer):
    max(0, 1 + max_{j != y} score_j - score_y).
    """
    batch_size = logits.size(0)
    correct = logits.gather(1, targets.view(-1, 1)).squeeze(1)

    other = logits.clone()
    other[torch.arange(batch_size, device=logits.device), targets] = -1e9
    max_other = other.max(dim=1).values

    return torch.clamp(1.0 + max_other - correct, min=0.0).mean()


@torch.no_grad()
def _accuracy(model, X, y, batch_size=512):
    model.eval()
    device = next(model.parameters()).device
    correct = 0
    total = 0
    for i in range(0, len(X), batch_size):
        xb = X[i : i + batch_size].to(device)
        yb = y[i : i + batch_size].to(device)
        preds = model(xb).argmax(dim=1)
        correct += int((preds == yb).sum().item())
        total += len(yb)
    return 100.0 * correct / total


def train_mlp_hinge(
    X_train,
    y_train,
    X_val,
    y_val,
    X_test,
    y_test,
    hidden_dim=128,
    epochs=50,
    lr=0.01,
    weight_decay=1e-4,
    batch_size=128,
    patience=8,
    seed=42,
    device=None,
    verbose=True,
):
    """Εκπαιδεύει MLP με early stopping στο validation και επιστρέφει μετρικές."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    X_train_t = torch.tensor(X_train, dtype=torch.float32)
    y_train_t = torch.tensor(y_train, dtype=torch.long)
    X_val_t = torch.tensor(X_val, dtype=torch.float32)
    y_val_t = torch.tensor(y_val, dtype=torch.long)
    X_test_t = torch.tensor(X_test, dtype=torch.float32)
    y_test_t = torch.tensor(y_test, dtype=torch.long)

    train_loader = DataLoader(
        TensorDataset(X_train_t, y_train_t), batch_size=batch_size, shuffle=True
    )

    num_classes = int(max(y_train.max(), y_val.max(), y_test.max())) + 1
    model = MLPHinge(X_train.shape[1], hidden_dim, num_classes).to(device)
    optimizer = torch.optim.Adam(
        model.parameters(), lr=lr, weight_decay=weight_decay
    )

    best_val = -1.0
    best_state = None
    best_epoch = 0
    history = {"epoch": [], "train_loss": [], "train_acc": [], "val_acc": []}
    bad_epochs = 0
    t0 = time.perf_counter()

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        total = 0

        for xb, yb in train_loader:
            xb = xb.to(device)
            yb = yb.to(device)
            optimizer.zero_grad()
            logits = model(xb)
            loss = multiclass_hinge_loss(logits, yb)
            loss.backward()
            optimizer.step()
            total_loss += float(loss.item()) * len(xb)
            total += len(xb)

        train_loss = total_loss / total
        train_acc = _accuracy(model, X_train_t, y_train_t)
        val_acc = _accuracy(model, X_val_t, y_val_t)

        history["epoch"].append(epoch)
        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["val_acc"].append(val_acc)

        if verbose and (epoch == 1 or epoch % 5 == 0 or epoch == epochs):
            print(
                f"    MLP epoch {epoch:02d}/{epochs} | loss={train_loss:.4f} "
                f"| train={train_acc:5.2f}% | val={val_acc:5.2f}%"
            )

        if val_acc > best_val:
            best_val = val_acc
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            bad_epochs = 0
        else:
            bad_epochs += 1
            if bad_epochs >= patience:
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    model.to(device)

    train_acc = _accuracy(model, X_train_t, y_train_t)
    val_acc = _accuracy(model, X_val_t, y_val_t)
    test_acc = _accuracy(model, X_test_t, y_test_t)
    elapsed = time.perf_counter() - t0

    return {
        "train_acc": train_acc,
        "val_acc": val_acc,
        "test_acc": test_acc,
        "best_val_acc": best_val,
        "best_epoch": best_epoch,
        "time_s": float(elapsed),
        "history": history,
    }
