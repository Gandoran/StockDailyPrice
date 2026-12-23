from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np

from scribe.results_json import load_result_json

def _make_label(result):
    pca_tag = "PCA" if result["apply_pca"] else "noPCA"
    return f"{result['model_name']} ({pca_tag})"


def plot_equity_curves(results, output_dir="plots", include_oracle=False, use_log_scale=False):
    fig, ax = plt.subplots(figsize=(11, 5))

    ref = results[0]
    days = np.arange(len(ref["prices"]))

    ax.plot(days, ref["buy_hold_curve"], label="Buy & Hold", linestyle="--", color="gray", linewidth=1.8)

    if include_oracle:
        ax.plot(days, ref["oracle_curve"], label="Oracle (max teorico)", linestyle=":", color="black", linewidth=1.6)

    for res in results:
        ax.plot(days, res["equity_curve"], label=_make_label(res), linewidth=2.0)

    if use_log_scale:
        ax.set_yscale("log")

    ax.set_title(f"Equity Curve - {ref['ticker']}")
    ax.set_xlabel("Giorni di test")
    ax.set_ylabel("Valore portafoglio ($)")
    ax.grid(True, alpha=0.3)
    ax.legend()

    out_path = Path(output_dir) / f"equity_{ref['ticker']}.png"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_price_and_signals(result, output_dir="plots"):
    prices = np.array(result["prices"])
    actions = np.array(result["actions"])
    days = np.arange(len(prices))

    buy_idx = np.where(actions == 1)[0]
    sell_idx = np.where(actions == 2)[0]

    fig, ax = plt.subplots(figsize=(11, 5))
    ax.plot(days, prices, label=f"Prezzo {result['ticker']}", color="steelblue", linewidth=1.5)
    ax.scatter(buy_idx, prices[buy_idx], marker="^", color="green", s=45, label="Buy (1)", zorder=3)
    ax.scatter(sell_idx, prices[sell_idx], marker="v", color="red", s=45, label="Sell (2)", zorder=3)

    label = _make_label(result)
    ax.set_title(f"Segnali di trading - {label} ({result['ticker']})")
    ax.set_xlabel("Giorni di test")
    ax.set_ylabel("Prezzo ($)")
    ax.grid(True, alpha=0.3)
    ax.legend()

    safe_name = f"{result['model_name'].lower()}_{result['ticker']}_{'pca' if result['apply_pca'] else 'nopca'}"
    out_path = Path(output_dir) / f"signals_{safe_name}.png"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_final_returns_bar(results, output_dir="plots", include_oracle=True):
    ref = results[0]
    labels = ["Buy & Hold"]
    returns_pct = [
        (ref["buy_hold_balance"] - ref["initial_balance"]) / ref["initial_balance"] * 100
    ]

    for res in results:
        labels.append(_make_label(res))
        ret = (res["final_balance"] - res["initial_balance"]) / res["initial_balance"] * 100
        returns_pct.append(ret)

    if include_oracle:
        labels.append("Oracle")
        returns_pct.append(
            (ref["oracle_balance"] - ref["initial_balance"]) / ref["initial_balance"] * 100
        )

    fig, ax = plt.subplots(figsize=(9, 5))
    bars = ax.bar(labels, returns_pct, color=["gray"] + ["tab:blue"] * len(results) + (["gold"] if include_oracle else []))
    ax.axhline(0, color="black", linewidth=0.8)

    ax.bar_label(bars, fmt="%.1f%%", padding=3)

    ax.set_title(f"Rendimento finale (%) - {ref['ticker']}")
    ax.set_ylabel("Rendimento (%)")
    ax.grid(True, axis="y", alpha=0.3)

    out_path = Path(output_dir) / f"returns_bar_{ref['ticker']}.png"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out_path


if __name__ == "__main__":
    result_files = ["results/dqn_AAPL_pca.json","results/lstm_AAPL_pca.json"]

    results = [load_result_json(p) for p in result_files]

    p1 = plot_equity_curves(results, include_oracle=False, use_log_scale=False)
    p2 = plot_final_returns_bar(results, include_oracle=True)
    print(f"Salvato: {p1}")
    print(f"Salvato: {p2}")

    for res in results:
        p_sig = plot_price_and_signals(res)
        print(f"Salvato: {p_sig}")