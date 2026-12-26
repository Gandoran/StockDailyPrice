import os
from stable_baselines3.common.callbacks import EvalCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3 import PPO, DQN

from scribe.preprocessing import get_processed_splits
from scribe.trading_env import TradingEnv

ALGO_MAP = {"DQN": DQN, "PPO": PPO}
DEFAULT_PARAMS = {
    "DQN": {"learning_rate": 1e-4},
    "PPO": {"learning_rate": 3e-4}
}


def train_agent(ticker="AAPL", apply_pca=True, algo="DQN", total_timestep=50000, initial_balance=10000.0, window_size=10, fee=0.001, trade_fraction=1.0, 
                reward_mode="log", invalid_action_penalty=0.0001, n_components=0.95, include_fundamentals=True, seed=42, eval_freq=2500, model_kwargs=None, df=None):
    algo_key = algo.upper()
    algo_cls = ALGO_MAP[algo_key]

    X_train, p_train, X_val, p_val, _, _ = get_processed_splits(
        ticker=ticker,
        apply_pca=apply_pca,
        n_components=n_components,
        df=df,
        include_fundamentals=include_fundamentals,
        window_size=window_size
    )

    os.makedirs("logs", exist_ok=True)
    pca_tag = "pca" if apply_pca else "nopca"
    run_name = f"{algo_key.lower()}_{ticker}_{pca_tag}"

    env_kwargs = dict(
        initial_balance=initial_balance,
        window_size=window_size,
        fee=fee,
        trade_fraction=trade_fraction,
        reward_mode=reward_mode,
        invalid_action_penalty=invalid_action_penalty
    )
    train_env = Monitor(TradingEnv(X=X_train, prices=p_train, **env_kwargs), filename=f"logs/{run_name}", allow_early_resets=True)
    val_env = Monitor(TradingEnv(X=X_val, prices=p_val, **env_kwargs))

    best_dir = f"models/best_{run_name}"
    #ogni 2500 step testa il modello sul validation set e salva il miglior checlpoint su best model
    eval_callback = EvalCallback(
        val_env,
        best_model_save_path=best_dir,
        log_path=f"logs/eval_{run_name}",
        eval_freq=eval_freq,
        n_eval_episodes=1,
        deterministic=True,
        render=False
    )

    params = {**DEFAULT_PARAMS[algo_key], **(model_kwargs or {})}
    model = algo_cls("MlpPolicy", train_env, seed=seed, verbose=1, **params)
    model.learn(total_timesteps=total_timestep, callback=eval_callback)

    best_model_path = os.path.join(best_dir, "best_model.zip")
    if os.path.exists(best_model_path): model = algo_cls.load(best_model_path, env=train_env)

    save_model(model, run_name)
    return model


def save_model(model, run_name: str):
    os.makedirs("models", exist_ok=True)
    save_path = f"models/{run_name}"
    model.save(save_path)