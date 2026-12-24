from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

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

def build_summary_dataframe(results):
    rows = []
    for res in results:
        init = res["initial_balance"]
        ret_pct = (res["final_balance"] - init) / init * 100
        bh_ret_pct = (res["buy_hold_balance"] - init) / init * 100

        agent_m = res.get("agent_metrics", {})
        bh_m = res.get("buy_hold_metrics", {})

        rows.append({
            "ticker": res["ticker"],
            "model": _make_label(res),
            "final_balance": round(res["final_balance"], 2),
            "return_pct": round(ret_pct, 2),
            "bh_return_pct": round(bh_ret_pct, 2),
            "excess_return_pct": round(ret_pct - bh_ret_pct, 2),
            "max_drawdown_pct": agent_m.get("max_drawdown_pct"),
            "bh_max_drawdown_pct": bh_m.get("max_drawdown_pct"),
            "sharpe_ratio": agent_m.get("sharpe_ratio"),
            "bh_sharpe_ratio": bh_m.get("sharpe_ratio"),
            "num_trades": agent_m.get("num_trades"),
        })

    df = pd.DataFrame(rows)
    return df.sort_values(["ticker", "return_pct"], ascending=[True, False])


def plot_excess_return_heatmap(summary_df, output_dir="plots"):
    pivot = summary_df.pivot(index="model", columns="ticker", values="excess_return_pct")

    fig, ax = plt.subplots(figsize=(max(7, len(pivot.columns) * 1.8), max(4, len(pivot.index) * 0.8)))
    vmax = max(abs(pivot.values.min()), abs(pivot.values.max()), 1.0)
    im = ax.imshow(pivot.values, cmap="RdYlGn", vmin=-vmax, vmax=vmax, aspect="auto")

    ax.set_xticks(np.arange(len(pivot.columns)))
    ax.set_yticks(np.arange(len(pivot.index)))
    ax.set_xticklabels(pivot.columns)
    ax.set_yticklabels(pivot.index)

    for i in range(len(pivot.index)):
        for j in range(len(pivot.columns)):
            val = pivot.values[i, j]
            if not np.isnan(val):
                ax.text(j, i, f"{val:+.1f}%", ha="center", va="center", color="black", fontsize=9)

    ax.set_title("Differenziale di rendimento vs Buy & Hold (%)")
    fig.colorbar(im, ax=ax, label="Excess Return (%)")

    out_path = Path(output_dir) / "heatmap_excess_return.png"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out_path


if __name__ == "__main__":
    results_dir = Path("results")
    json_files = sorted(results_dir.glob("*.json"))

    if not json_files:
        raise FileNotFoundError("Nessun file .json trovato in results/")

    results = [load_result_json(p) for p in json_files]

    # 1. Tabella riassuntiva CSV + stampa rapida a terminale
    summary_df = build_summary_dataframe(results)
    summary_path = results_dir / "summary_metrics.csv"
    summary_df.to_csv(summary_path, index=False)
    print(f"Tabella riassuntiva salvata in: {summary_path}\n")
    print(summary_df.to_string(index=False))

    # 2. Heatmap globale (se c'è almeno un risultato)
    heatmap_path = plot_excess_return_heatmap(summary_df)
    print(f"\nSalvato: {heatmap_path}")

    # 3. Grafici raggruppati per ticker
    tickers = sorted({res["ticker"] for res in results})
    for ticker in tickers:
        ticker_results = [r for r in results if r["ticker"] == ticker]
        print(f"Salvato: {plot_equity_curves(ticker_results)}")
        print(f"Salvato: {plot_final_returns_bar(ticker_results)}")
        for res in ticker_results:
            plot_price_and_signals(res)