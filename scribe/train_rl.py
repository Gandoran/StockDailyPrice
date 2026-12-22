import os
from stable_baselines3.common.monitor import Monitor
from stable_baselines3 import PPO, DQN

from scribe.preprocessing import get_processed_data
from scribe.trading_env import TradingEnv

def train_agent(ticker="AAPL",apply_pca=True,algo="DQN",total_timestep=50000, initial_balance=10000, window_size=10, fee=0.001):
    X_train, prices_train, _, _ = get_processed_data(ticker,apply_pca,n_components=0.95)
    os.makedirs("logs", exist_ok=True)
    pca_tag = "pca" if apply_pca else "nopca"
    run_name = f"{algo.lower()}_{ticker}_{pca_tag}"
    env = TradingEnv(
        X=X_train,
        prices=prices_train,
        initial_balance=initial_balance,
        window_size=window_size,
        fee=fee,
    )
    env = Monitor(env, filename=f"logs/{run_name}", allow_early_resets=True)
    if algo.upper() == "DQN": model = DQN("MlpPolicy", env, learning_rate=1e-4, seed=42, verbose=1)
    elif algo.upper() == "PPO": model = PPO("MlpPolicy", env, learning_rate=3e-4, seed=42, verbose=1)
    model.learn(total_timesteps=total_timestep)
    save_model(model, run_name)
    return model


def save_model(model, run_name: str):
    os.makedirs("models", exist_ok=True)
    save_path = f"models/{run_name}"
    model.save(save_path)

if __name__ == "__main__":
    train_agent(ticker="AAPL", apply_pca=True, algo="DQN", total_timestep=50000)
    train_agent(ticker="AAPL", apply_pca=False, algo="DQN", total_timestep=50000)