import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from pathlib import Path
from scribe.preprocessing import get_processed_data
from scribe.trading_env import TradingEnv


def create_sequences(X, prices, window_size=10):
    sequences = []
    labels = []
    for t in range(window_size, len(prices) - 1):
        seq = X[t - window_size : t]
        target = 1.0 if prices[t + 1] > prices[t] else 0.0
        sequences.append(seq)
        labels.append(target)

    X_seq = np.array(sequences, dtype=np.float32)
    y_seq = np.array(labels, dtype=np.float32)
    return X_seq, y_seq


class PriceLSTM(nn.Module):
    def __init__(self, input_size, hidden_size=64, num_layers=2, dropout=0.2):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.fc = nn.Linear(hidden_size, 1)

    def forward(self, x):
        lstm_out, _ = self.lstm(x)
        last_hidden = lstm_out[:, -1, :]
        logit = self.fc(last_hidden)
        return logit.squeeze(-1)

def train_dl_model(ticker="AAPL", apply_pca=True, window_size=10, hidden_size=64, num_layers=2, epochs=20, batch_size=32, lr=1e-3, seed=42):
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    X_train, prices_train, _, _ = get_processed_data(ticker=ticker, apply_pca=apply_pca, n_components=0.95)
    X_seq, y_seq = create_sequences(X_train, prices_train, window_size=window_size)

    dataset = TensorDataset(torch.tensor(X_seq), torch.tensor(y_seq))
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

    model = PriceLSTM(input_size=X_train.shape[1], hidden_size=hidden_size, num_layers=num_layers,).to(device)

    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    model.train()
    for epoch in range(1, epochs + 1):
        epoch_loss = 0.0
        for batch_X, batch_y in loader:
            batch_X, batch_y = batch_X.to(device), batch_y.to(device)

            optimizer.zero_grad()
            logits = model(batch_X)
            loss = criterion(logits, batch_y)
            loss.backward()
            optimizer.step()

            epoch_loss += loss.item() * len(batch_y)

        if epoch == 1 or epoch % 5 == 0 or epoch == epochs:
            avg_loss = epoch_loss / len(dataset)
            print(f"[LSTM {ticker}] Epoch {epoch:02d}/{epochs} - Loss: {avg_loss:.4f}")

    pca_tag = "pca" if apply_pca else "nopca"
    model_path = Path("models") / f"lstm_{ticker}_{pca_tag}.pt"
    model_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), model_path)

    return model, device

def evaluate_dl_agent(model, device, X_test, prices_test, initial_balance=10000.0, window_size=10, fee=0.001, trade_fraction=1.0, buy_threshold=0.55, sell_threshold=0.45):
    env = TradingEnv(
        X=X_test,
        prices=prices_test,
        initial_balance=initial_balance,
        window_size=window_size,
        fee=fee,
        trade_fraction=trade_fraction,
    )
    _, _ = env.reset()
    done = False
    equity_curve = []
    actions = []
    steps = []

    model.eval()
    with torch.no_grad():
        while not done:
            start = env.current_step - window_size
            seq = X_test[start : env.current_step]
            seq_tensor = torch.tensor(seq, dtype=torch.float32).unsqueeze(0).to(device)

            prob_up = torch.sigmoid(model(seq_tensor)).item()

            if prob_up > buy_threshold:
                action = TradingEnv.BUY
            elif prob_up < sell_threshold:
                action = TradingEnv.SELL
            else:
                action = TradingEnv.HOLD

            _, _, terminated, truncated, info = env.step(action)
            done = terminated or truncated
            equity_curve.append(float(info["net_worth"]))
            actions.append(int(info["executed_action"]))
            steps.append(int(info["step"]))

    return equity_curve, actions, steps