from scribe.baseline import compute_buy_and_hold, compute_oracle
from scribe.preprocessing import get_processed_data
from scribe.results_json import build_result_payload, save_result_json
from scribe.trading_env import TradingEnv
from scribe.train_dl import evaluate_dl_agent, train_dl_model
from scribe.train_rl import train_agent


def evaluate_rl_agent(model, X_test, prices_test, initial_balance, window_size, fee):
    env = TradingEnv(
        X=X_test,
        prices=prices_test,
        initial_balance=initial_balance,
        window_size=window_size,
        fee=fee,
    )
    obs, _ = env.reset()
    done = False
    equity_curve, actions, steps = [], [], []

    while not done:
        action, _ = model.predict(obs, deterministic=True)
        obs, _, terminated, truncated, info = env.step(int(action))
        done = terminated or truncated

        equity_curve.append(float(info["net_worth"]))
        steps.append(int(info["step"]))
        actions.append(int(info["executed_action"]))

    return equity_curve, actions, steps


def _finalize_and_save( model_name, ticker, apply_pca, initial_balance, fee, window_size, prices_test, equity_curve, actions, steps,):
    eval_prices = [float(prices_test[s]) for s in steps]
    buy_hold_curve = compute_buy_and_hold(eval_prices, initial_balance, fee)
    oracle_curve = compute_oracle(eval_prices, initial_balance, fee)

    payload = build_result_payload(
        model_name=model_name,
        ticker=ticker,
        apply_pca=apply_pca,
        initial_balance=initial_balance,
        fee=fee,
        window_size=window_size,
        eval_prices=eval_prices,
        equity_curve=equity_curve,
        buy_hold_curve=buy_hold_curve,
        oracle_curve=oracle_curve,
        actions=actions,
    )
    saved_path = save_result_json(payload)
    print(f"[{model_name} | {ticker} | pca={apply_pca}] Salvato in: {saved_path}")
    print(
        f"  Final: {payload['final_balance']:.2f} | "
        f"Buy & Hold: {payload['buy_hold_balance']:.2f} | "
        f"Oracle: {payload['oracle_balance']:.2f}"
    )


def run_rl_experiment(ticker, algo, apply_pca, total_timestep=50000, initial_balance=10000.0, window_size=10, fee=0.001):
    model = train_agent(
        ticker=ticker,
        apply_pca=apply_pca,
        algo=algo,
        total_timestep=total_timestep,
        initial_balance=initial_balance,
        window_size=window_size,
        fee=fee
    )
    _, _, X_test, prices_test = get_processed_data(ticker=ticker, apply_pca=apply_pca, n_components=0.95)
    equity_curve, actions, steps = evaluate_rl_agent(
        model, X_test, prices_test, initial_balance, window_size, fee
    )
    _finalize_and_save(algo.upper(), ticker, apply_pca, initial_balance, fee, window_size, prices_test, equity_curve, actions, steps)


def run_dl_experiment( ticker, apply_pca, window_size=10, epochs=20, initial_balance=10000.0, fee=0.001, trade_fraction=1.0, buy_threshold=0.55, sell_threshold=0.45):
    model, device = train_dl_model(ticker=ticker, apply_pca=apply_pca, window_size=window_size, epochs=epochs)
    _, _, X_test, prices_test = get_processed_data(ticker=ticker, apply_pca=apply_pca, n_components=0.95)
    equity_curve, actions, steps = evaluate_dl_agent(
        model=model,
        device=device,
        X_test=X_test,
        prices_test=prices_test,
        initial_balance=initial_balance,
        window_size=window_size,
        fee=fee,
        trade_fraction=trade_fraction,
        buy_threshold=buy_threshold,
        sell_threshold=sell_threshold,
    )
    _finalize_and_save("LSTM", ticker, apply_pca, initial_balance, fee, window_size,prices_test, equity_curve, actions, steps)


def main():
    tickers = ["AAPL", "KO", "IBM", "TSLA"]
    pca_options = [True, False]
    rl_algos = ["DQN", "PPO"]

    for ticker in tickers:
        for apply_pca in pca_options:
            for algo in rl_algos:
                run_rl_experiment(ticker=ticker, algo=algo, apply_pca=apply_pca)
            run_dl_experiment(ticker=ticker, apply_pca=apply_pca, epochs=20)


if __name__ == "__main__":
    main()