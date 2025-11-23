# common/model_def.py
import torch
import torch.nn as nn
import torch.optim as optim
from common.utils import load_unsw_dataset


class ThreatClassifierNet(nn.Module):
    def __init__(self, input_dim, hidden_dims=(128, 64)):
        super().__init__()
        layers = []
        prev = input_dim
        for h in hidden_dims:
            layers.append(nn.Linear(prev, h))
            layers.append(nn.ReLU())
            prev = h
        layers.append(nn.Linear(prev, 2))  # binary: benign vs malicious
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


def train_threat_classifier(epochs=5, batch_size=128, lr=1e-3):
    import numpy as np
    from torch.utils.data import TensorDataset, DataLoader

    X_train, X_test, y_train, y_test = load_unsw_dataset(sample_size=5000)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    input_dim = X_train.shape[1]
    model = ThreatClassifierNet(input_dim).to(device)

    X_train_t = torch.tensor(X_train, dtype=torch.float32)
    y_train_t = torch.tensor(y_train, dtype=torch.long)
    train_ds = TensorDataset(X_train_t, y_train_t)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)

    optimizer = optim.Adam(model.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss()

    model.train()
    for epoch in range(1, epochs + 1):
        total_loss = 0.0
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * xb.size(0)
        print(f"[DL] Epoch {epoch}/{epochs}, loss={total_loss / len(train_ds):.4f}")

    # Simple eval
    model.eval()
    X_test_t = torch.tensor(X_train, dtype=torch.float32).to(device)
    y_test_t = torch.tensor(y_train, dtype=torch.long).to(device)
    with torch.no_grad():
        logits = model(X_test_t)
        preds = torch.argmax(logits, dim=1)
        acc = (preds == y_test_t).float().mean().item()
    print(f"[DL] Training-set accuracy ~ {acc:.3f}")

    return model, input_dim