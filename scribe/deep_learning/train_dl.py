import copy
import json
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from scribe.deep_learning.dl_eval import evaluate_loss, print_prob_diagnostics
from scribe.deep_learning.dl_models import PriceLSTM, create_sequences
from scribe.preprocessing import get_processed_splits


def _make_loader(X, prices, window_size, batch_size, shuffle):
    X_seq, y_seq = create_sequences(X, prices, window_size=window_size)
    dataset = TensorDataset(torch.from_numpy(X_seq), torch.from_numpy(y_seq))
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle)


def _train_one_epoch(model, loader, criterion, optimizer, device):
    model.train()
    total_loss = 0.0
    total_samples = 0

    for batch_X, batch_y in loader:
        batch_X, batch_y = batch_X.to(device), batch_y.to(device)
        optimizer.zero_grad()
        logits = model(batch_X)
        loss = criterion(logits, batch_y)
        loss.backward()
        optimizer.step()

        batch_len = len(batch_y)
        total_loss += loss.item() * batch_len
        total_samples += batch_len

    return total_loss / total_samples

def _save_history(history, ticker, pca_tag):
    log_path = Path("logs") / f"lstm_{ticker}_{pca_tag}_history.json"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with open(log_path, "w", encoding="utf-8") as f: json.dump(history, f, indent=2)

def train_dl_model(ticker="AAPL", apply_pca=True, n_components=0.95, include_fundamentals=True, window_size=10, hidden_size=64, num_layers=2, dropout=0.2, epochs=30,
                    batch_size=32, lr=1e-3, weight_decay=1e-4, patience=5, seed=42, df=None):
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device("cuda")

    X_train, p_train, X_val, p_val, _, _ = get_processed_splits(
        ticker=ticker,
        apply_pca=apply_pca,
        n_components=n_components,
        df=df,
        include_fundamentals=include_fundamentals,
        window_size=window_size
    )

    train_loader = _make_loader(X_train, p_train, window_size, batch_size, shuffle=True)
    val_loader = _make_loader(X_val, p_val, window_size, batch_size, shuffle=False)

    model = PriceLSTM(
        input_size=X_train.shape[1],
        hidden_size=hidden_size,
        num_layers=num_layers,
        dropout=dropout
    ).to(device)

    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)

    best_val_loss = float("inf")
    best_state, best_val_probs, best_val_targets = None, None, None
    epochs_no_improve = 0
    history = {"train_loss": [], "val_loss": []}

    for epoch in range(1, epochs + 1):
        train_loss = _train_one_epoch(model, train_loader, criterion, optimizer, device)
        val_loss, val_probs, val_targets = evaluate_loss(model, val_loader, criterion, device)

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_state = copy.deepcopy(model.state_dict())
            best_val_probs, best_val_targets = val_probs, val_targets
            epochs_no_improve = 0
        else: epochs_no_improve += 1

        if epochs_no_improve >= patience: break

    if best_state is not None:
        model.load_state_dict(best_state)
        print_prob_diagnostics(best_val_probs, best_val_targets, ticker)

    pca_tag = "pca" if apply_pca else "nopca"
    model_path = Path("models") / f"lstm_{ticker}_{pca_tag}.pt"
    model_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), model_path)
    _save_history(history, ticker, pca_tag)

    return model, device