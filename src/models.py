"""Model definitions: GBM wrappers and PyTorch MLP."""

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import roc_auc_score

from .config import DEVICE


# ── PyTorch MLP ──────────────────────────────────────────────────────────────

class HeartMLP(nn.Module):
    def __init__(self, n_features: int, hidden: list[int] = None, dropout: float = 0.3):
        super().__init__()
        if hidden is None:
            hidden = [512, 256, 128]
        layers = []
        in_dim = n_features
        for h in hidden:
            layers += [nn.Linear(in_dim, h), nn.BatchNorm1d(h), nn.GELU(), nn.Dropout(dropout)]
            in_dim = h
        layers.append(nn.Linear(in_dim, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x).squeeze(-1)


def train_mlp_fold(
    X_tr, y_tr, X_va, y_va, X_test,
    seed: int, n_epochs: int = 300, patience: int = 30, batch_size: int = 256,
):
    """Train MLP for one fold, returning (oof_preds, test_preds)."""
    torch.manual_seed(seed)
    model = HeartMLP(X_tr.shape[1]).to(DEVICE)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=n_epochs)
    criterion = nn.BCEWithLogitsLoss()

    Xtr_t = torch.FloatTensor(X_tr.values).to(DEVICE)
    ytr_t = torch.FloatTensor(y_tr).to(DEVICE)
    Xva_t = torch.FloatTensor(X_va.values).to(DEVICE)
    Xte_t = torch.FloatTensor(X_test.values).to(DEVICE)

    dl = DataLoader(TensorDataset(Xtr_t, ytr_t), batch_size=batch_size, shuffle=True)

    best_auc, best_oof, best_test = 0.0, None, None
    counter = 0

    for _ in range(n_epochs):
        model.train()
        for xb, yb in dl:
            optimizer.zero_grad()
            criterion(model(xb), yb).backward()
            optimizer.step()
        scheduler.step()

        model.eval()
        with torch.no_grad():
            oof = torch.sigmoid(model(Xva_t)).cpu().numpy()
            auc = roc_auc_score(y_va, oof)
            if auc > best_auc:
                best_auc = auc
                best_oof = oof
                best_test = torch.sigmoid(model(Xte_t)).cpu().numpy()
                counter = 0
            else:
                counter += 1
                if counter >= patience:
                    break

    return best_oof, best_test
