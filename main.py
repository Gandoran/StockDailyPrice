from stable_baselines3 import DQN, PPO

from scribe.preprocessing import get_processed_data
from scribe.results_json import build_result_payload, save_result_json
from scribe.trading_env import TradingEnv
from scribe.train_rl import train_agent


def evaluate_agent(model, X_test, prices_test, initial_balance, window_size, fee):
    env = TradingEnv(
        X=X_test,
        prices=prices_test,
        initial_balance=initial_balance,
        window_size=window_size,
        fee=fee,
    )
    obs, _ = env.reset()
    done = False
    equity_curve = []
    actions = []
    steps = []

    while not done:
        action, _ = model.predict(obs, deterministic=True)
        obs, _, terminated, truncated, info = env.step(int(action))
        done = terminated or truncated

        equity_curve.append(float(info["net_worth"]))
        steps.append(int(info["step"]))
        actions.append(int(info["executed_action"]))

    return equity_curve, actions, steps


def compute_buy_and_hold(eval_prices, initial_balance, fee):
    shares = (initial_balance * (1 - fee)) / eval_prices[0]
    return [float(shares * price) for price in eval_prices]


def compute_oracle(eval_prices, initial_balance, fee):
    cash = initial_balance
    hold = (initial_balance * (1 - fee)) / eval_prices[0]
    oracle_curve = [float(max(cash, hold * eval_prices[0]))]

    for price in eval_prices[1:]:
        new_cash = max(cash, hold * price * (1 - fee))
        new_hold = max(hold, (cash * (1 - fee)) / price)
        cash, hold = new_cash, new_hold
        oracle_curve.append(float(max(cash, hold * price)))

    return oracle_curve


def run_experiment(ticker="AAPL", algo="DQN", apply_pca=True, total_timestep=50000, initial_balance=10000, window_size=10, fee=0.001):
    model = train_agent(
        ticker=ticker,
        apply_pca=apply_pca,
        algo=algo,
        total_timestep=total_timestep,
        initial_balance=initial_balance,
        window_size=window_size,
        fee=fee,
    )
    _, _, X_test, prices_test = get_processed_data(
        ticker=ticker,
        apply_pca=apply_pca,
        n_components=0.95,
    )
    equity_curve, actions, steps = evaluate_agent(
        model, X_test, prices_test, initial_balance, window_size, fee
    )
    eval_prices = [float(prices_test[s]) for s in steps]
    buy_hold_curve = compute_buy_and_hold(eval_prices, initial_balance, fee)
    oracle_curve = compute_oracle(eval_prices, initial_balance, fee)

    payload = build_result_payload(
        model_name=algo.upper(),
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
    print(f"Risultati salvati in: {saved_path}")
    print(
        f"Final: {payload['final_balance']:.2f} | "
        f"Buy & Hold: {payload['buy_hold_balance']:.2f} | "
        f"Oracle: {payload['oracle_balance']:.2f}"
    )


if __name__ == "__main__":
    run_experiment(ticker="AAPL", algo="DQN", apply_pca=True)