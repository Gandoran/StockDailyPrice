import numpy as np
import gymnasium as gym
from gymnasium import spaces

#only test purpose
from preprocessing import get_processed_data
from stable_baselines3.common.env_checker import check_env

class TradingEnv(gym.Env):
    def __init__(self, X, prices, initial_balance=10000.0, window_size=10, fee=0.001):
        super().__init__()
        self.X = X
        self.prices = prices
        self.initial_balance = initial_balance
        self.window_size = window_size
        self.fee = fee
        self.action_space = spaces.Discrete(3) #0 hold, 1 buy, 2 sell   
        self.observation_space = spaces.Box(low=-np.inf, high=np.inf, shape=((window_size*X.shape[1])+1,), dtype=np.float32)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.balance = float(self.initial_balance)
        self.shares_held = 0.0
        self.net_worth = float(self.initial_balance)
        self.current_step = self.window_size
        return self._get_observation(), {"net_worth": self.net_worth}

    def step(self,action):
        prev_net_worth = self.net_worth
        current_price = self.prices[self.current_step]
        if action == 1:
            if self.balance > 0:
                self.shares_held = self.balance*(1-self.fee)/current_price
                self.balance = 0
        elif action == 2:
            if self.shares_held > 0:
                self.balance = self.shares_held*current_price*(1-self.fee)
                self.shares_held = 0
        self.current_step += 1
        next_price = self.prices[self.current_step]
        self.net_worth = self.balance + (self.shares_held*next_price)
        reward = float((self.net_worth - prev_net_worth) / prev_net_worth)
        return self._get_observation(), reward, self.current_step >= len(self.prices) - 1, False, {"net_worth": self.net_worth, "step": self.current_step}

    def _get_observation(self):
        window_flat = self.X[self.current_step - self.window_size : self.current_step].flatten()
        has_shares = 1.0 if self.shares_held > 0 else 0.0
        return np.append(window_flat, has_shares).astype(np.float32)