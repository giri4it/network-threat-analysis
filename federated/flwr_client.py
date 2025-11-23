# federated/flwr_client.py
import flwr as fl
import numpy as np
import torch
from torch.utils.data import TensorDataset, DataLoader

from common.utils import load_unsw_dataset
from common.model_def import ThreatClassifierNet


class NTAClient(fl.client.NumPyClient):
    def __init__(self, cid: str):
        self.cid = cid
        X_train, X_test, y_train, y_test = load_unsw_dataset(sample_size=2000)
        self.X_train, self.y_train = X_train, y_train
        self.X_test, self.y_test = X_test, y_test

        input_dim = self.X_train.shape[1]
        self.model = ThreatClassifierNet(input_dim)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(self.device)

    def get_parameters(self, config=None):
        return [p.detach().cpu().numpy() for p in self.model.parameters()]

    def set_parameters(self, parameters):
        for p, new_w in zip(self.model.parameters(), parameters):
            p.data = torch.tensor(new_w, dtype=p.data.dtype, device=self.device)

    def fit(self, parameters, config=None):
        self.set_parameters(parameters)

        X_t = torch.tensor(self.X_train, dtype=torch.float32).to(self.device)
        y_t = torch.tensor(self.y_train, dtype=torch.long).to(self.device)
        ds = TensorDataset(X_t, y_t)
        loader = DataLoader(ds, batch_size=64, shuffle=True)

        optimizer = torch.optim.Adam(self.model.parameters(), lr=1e-3)
        loss_fn = torch.nn.CrossEntropyLoss()

        self.model.train()
        for epoch in range(1):
            total = 0.0
            for xb, yb in loader:
                optimizer.zero_grad()
                logits = self.model(xb)
                loss = loss_fn(logits, yb)
                loss.backward()
                optimizer.step()
                total += loss.item() * xb.size(0)
        print(f"[FL][{self.cid}] Local training loss: {total/len(ds):.4f}")

        return self.get_parameters(), len(ds), {}

    def evaluate(self, parameters, config=None):
        self.set_parameters(parameters)
        X_t = torch.tensor(self.X_test, dtype=torch.float32).to(self.device)
        y_t = torch.tensor(self.y_test, dtype=torch.long).to(self.device)
        self.model.eval()
        with torch.no_grad():
            logits = self.model(X_t)
            preds = torch.argmax(logits, dim=1)
            loss_fn = torch.nn.CrossEntropyLoss()
            loss = loss_fn(logits, y_t).item()
            acc = (preds == y_t).float().mean().item()
        print(f"[FL][{self.cid}] Eval loss={loss:.4f}, acc={acc:.3f}")
        return float(loss), len(self.X_test), {"accuracy": float(acc)}


def main():
    cid = "client-1"
    client = NTAClient(cid)
    fl.client.start_numpy_client(
        server_address="127.0.0.1:8080", client=client
    )


if __name__ == "__main__":
    main()