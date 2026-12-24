import json
from pathlib import Path

from scribe.metrics import compute_metrics


def build_result_payload(*, model_name, ticker, apply_pca, initial_balance, fee, window_size, 
                         eval_prices, equity_curve, buy_hold_curve, oracle_curve, actions
    ):
    return {
        "model_name": model_name,
        "ticker": ticker,
        "apply_pca": bool(apply_pca),
        "initial_balance": float(initial_balance),
        "fee": float(fee),
        "window_size": int(window_size),
        "final_balance": float(equity_curve[-1]),
        "buy_hold_balance": float(buy_hold_curve[-1]),
        "oracle_balance": float(oracle_curve[-1]),
        "prices": eval_prices,
        "equity_curve": equity_curve,
        "buy_hold_curve": buy_hold_curve,
        "oracle_curve": oracle_curve,
        "actions": actions,
        "agent_metrics": compute_metrics(equity_curve, actions),
        "buy_hold_metrics": compute_metrics(buy_hold_curve),
    }


def save_result_json(payload, output_dir="results"):
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    pca_tag = "pca" if payload["apply_pca"] else "nopca"
    filename = f"{payload['model_name'].lower()}_{payload['ticker']}_{pca_tag}.json"
    file_path = output_path / filename

    with file_path.open("w", encoding="utf-8") as f: json.dump(payload, f, indent=2)

    return file_path

def load_result_json(file_path):
    with Path(file_path).open("r", encoding="utf-8") as f:
        return json.load(f)