import numpy as np


def compute_max_drawdown(equity_curve):
    equity = np.array(equity_curve, dtype=np.float64)
    if len(equity) == 0: return 0.0
    running_max = np.maximum.accumulate(equity)
    drawdowns = (equity - running_max) / running_max
    return float(np.min(drawdowns) * 100)  # es. -24.5 (%)


def compute_sharpe_ratio(equity_curve, periods_per_year=252, risk_free_rate=0.0):
    equity = np.array(equity_curve, dtype=np.float64)
    if len(equity) < 2: return 0.0
    daily_returns = np.diff(equity) / equity[:-1]
    excess_returns = daily_returns - (risk_free_rate / periods_per_year)
    std = np.std(excess_returns)
    if std == 0: return 0.0
    return float(np.mean(excess_returns) / std * np.sqrt(periods_per_year))


def compute_num_trades(actions):
    return int(sum(1 for a in actions if a != 0))

def compute_metrics(equity_curve, actions=None):
    metrics = {
        "max_drawdown_pct": round(compute_max_drawdown(equity_curve), 2),
        "sharpe_ratio": round(compute_sharpe_ratio(equity_curve), 3),
    }
    if actions is not None: metrics["num_trades"] = compute_num_trades(actions)
    return metrics