"""Training utilities for ECG PyTorch models."""

import copy
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader


def train_model(model, train_loader, val_loader, device, epochs=50,
                learning_rate=1e-3, class_weights=None, checkpoint_path=None,
                patience=8, loss_type="weighted_ce", focal_gamma=2.0):
    """Train with AdamW, validation early stopping, and optional checkpointing."""
    model = model.to(device)
    weights = None if class_weights is None else torch.as_tensor(class_weights, dtype=torch.float32, device=device)
    def criterion(logits, targets):
        if loss_type == "weighted_ce":
            return nn.CrossEntropyLoss(weight=weights)(logits, targets)
        if loss_type == "focal":
            log_probs = torch.log_softmax(logits, dim=1)
            log_pt = log_probs.gather(1, targets.unsqueeze(1)).squeeze(1)
            pt = log_pt.exp()
            sample_weights = (1.0 - pt).pow(focal_gamma)
            if weights is not None:
                sample_weights = sample_weights * weights.gather(0, targets)
            return -(sample_weights * log_pt).mean()
        raise ValueError(f"unsupported loss_type: {loss_type}")
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=3)
    history = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}
    best_state, best_val = None, float("inf")
    stale = 0

    for epoch in range(epochs):
        model.train()
        train_loss = train_correct = train_total = 0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            logits = model(x)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * y.size(0)
            train_correct += (logits.argmax(1) == y).sum().item()
            train_total += y.size(0)

        model.eval()
        val_loss = val_correct = val_total = 0
        with torch.no_grad():
            for x, y in val_loader:
                x, y = x.to(device), y.to(device)
                logits = model(x)
                loss = criterion(logits, y)
                val_loss += loss.item() * y.size(0)
                val_correct += (logits.argmax(1) == y).sum().item()
                val_total += y.size(0)

        train_loss /= max(train_total, 1)
        val_loss /= max(val_total, 1)
        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["train_acc"].append(train_correct / max(train_total, 1))
        history["val_acc"].append(val_correct / max(val_total, 1))
        scheduler.step(val_loss)
        if val_loss < best_val:
            best_val, stale = val_loss, 0
            best_state = copy.deepcopy(model.state_dict())
        else:
            stale += 1
        if stale >= patience:
            break

    if best_state is not None:
        model.load_state_dict(best_state)
        if checkpoint_path:
            path = Path(checkpoint_path)
            path.parent.mkdir(parents=True, exist_ok=True)
            torch.save({"model_state": best_state, "history": history}, path)
    return model, history
