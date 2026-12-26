import numpy as np
import torch

from scribe.trading_env import TradingEnv


def evaluate_loss(model, loader, criterion, device):
    model.eval()
    total_loss = 0.0
    total_samples = 0
    all_probs, all_targets = [], []

    with torch.no_grad():
        for batch_X, batch_y in loader:
            batch_X, batch_y = batch_X.to(device), batch_y.to(device)
            logits = model(batch_X)
            loss = criterion(logits, batch_y)

            batch_len = len(batch_y)
            total_loss += loss.item() * batch_len
            total_samples += batch_len

            all_probs.append(torch.sigmoid(logits).cpu().numpy())
            all_targets.append(batch_y.cpu().numpy())

    avg_loss = total_loss / total_samples
    probs = np.concatenate(all_probs)
    targets = np.concatenate(all_targets)
    return avg_loss, probs, targets


def print_prob_diagnostics(probs, targets, ticker):
    acc_05 = float(np.mean((probs >= 0.5) == targets))
    print(
        f"[LSTM {ticker} Val Diagnostics] "
        f"prob min={probs.min():.3f}, mean={probs.mean():.3f}, max={probs.max():.3f} | "
        f"% up reali={targets.mean():.3f} | acc@0.5={acc_05:.3f}"
    )


def evaluate_dl_agent(model, device, X_test, prices_test, initial_balance=10000.0, window_size=10, fee=0.001, trade_fraction=1.0, buy_threshold=0.55, sell_threshold=0.45):
    env = TradingEnv(
        X=X_test,
        prices=prices_test,
        initial_balance=initial_balance,
        window_size=window_size,
        fee=fee,
        trade_fraction=trade_fraction
    )
    _, _ = env.reset()
    done = False
    equity_curve, actions, steps = [], [], []

    model.eval()
    with torch.no_grad():
        while not done:
            start = env.current_step - window_size
            seq = X_test[start : env.current_step]
            seq_tensor = torch.tensor(seq, dtype=torch.float32).unsqueeze(0).to(device)

            prob_up = torch.sigmoid(model(seq_tensor)).item()

            if prob_up > buy_threshold: action = TradingEnv.BUY
            elif prob_up < sell_threshold: action = TradingEnv.SELL
            else: action = TradingEnv.HOLD

            _, _, terminated, truncated, info = env.step(action)
            done = terminated or truncated
            equity_curve.append(float(info["net_worth"]))
            actions.append(int(info["executed_action"]))
            steps.append(int(info["step"]))

    return equity_curve, actions, steps