import numpy as np
import gymnasium as gym
from gymnasium import spaces

class TradingEnv(gym.Env):
    HOLD = 0
    BUY = 1
    SELL = 2
    EPS = 1e-6

    def __init__(self, X, prices, initial_balance=10000.0, window_size=10, fee=0.001, trade_fraction=1.0,reward_mode="simple", invalid_action_penalty=0.0):
        super().__init__()
        self.X = X
        self.prices = prices
        self.initial_balance = initial_balance
        self.window_size = window_size
        self.fee = fee
        self.action_space = spaces.Discrete(3) #0 hold, 1 buy, 2 sell 
        self.trade_fraction = trade_fraction
        self.avg_entry_price = 0.0
        obs_dim = (window_size * X.shape[1]) + 2
        self.observation_space = spaces.Box(low=-np.inf, high=np.inf, shape=(obs_dim,), dtype=np.float32)
        self.reward_mode = reward_mode
        self.invalid_action_penalty = invalid_action_penalty
        self.balance = self.initial_balance
        self.shares_held = 0.0
        self.net_worth = self.initial_balance
        self.current_step = self.window_size

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.balance = float(self.initial_balance)
        self.shares_held = 0.0
        self.net_worth = float(self.initial_balance)
        self.current_step = self.window_size
        self.avg_entry_price = 0.0
        return self._get_observation(), {"net_worth": self.net_worth}

    def step(self, action):
        prev_net_worth = self.net_worth
        current_price = self.prices[self.current_step]
        executed_action, is_invalid = self._execute_action(action, current_price)

        self.current_step += 1
        next_price = self.prices[self.current_step]
        self.net_worth = self.balance + (self.shares_held * next_price)

        reward = self._compute_reward(prev_net_worth, self.net_worth, is_invalid)
        terminated = self.current_step >= len(self.prices) - 1
        info = {
            "net_worth": self.net_worth,
            "step": self.current_step,
            "executed_action": executed_action,
            "invalid_action": is_invalid,
        }
        return self._get_observation(), reward, terminated, False, info

    def _execute_action(self, action, current_price):
        if action == self.BUY: return self._execute_buy(current_price)
        if action == self.SELL: return self._execute_sell(current_price)
        return self.HOLD, False

    def _execute_buy(self, current_price):
        if self.balance <= self.EPS: return self.HOLD, True

        amount_to_spend = self.balance * self.trade_fraction
        new_shares = (amount_to_spend * (1 - self.fee)) / current_price
        total_shares = self.shares_held + new_shares

        self.avg_entry_price = (self.shares_held * self.avg_entry_price + new_shares * current_price) / total_shares
        self.shares_held = total_shares
        self.balance -= amount_to_spend
        return self.BUY, False

    def _execute_sell(self, current_price):
        if self.shares_held <= self.EPS: return self.HOLD, True

        shares_to_sell = self.shares_held * self.trade_fraction
        self.balance += shares_to_sell * current_price * (1 - self.fee)
        self.shares_held -= shares_to_sell

        if self.shares_held <= self.EPS:
            self.shares_held = 0.0
            self.avg_entry_price = 0.0
        return self.SELL, False

    def _compute_reward(self, prev_net_worth, current_net_worth, is_invalid):
        if prev_net_worth <= 0 or current_net_worth <= 0: return 0.0
        if self.reward_mode == "log": reward = float(np.log(current_net_worth / prev_net_worth))
        else: reward = float((current_net_worth - prev_net_worth) / prev_net_worth)
        if is_invalid: reward -= self.invalid_action_penalty
        return reward

    def _get_portfolio_state(self):
        current_price = self.prices[self.current_step]
        position_ratio = ((self.shares_held * current_price) / self.net_worth
            if self.net_worth > 0
            else 0.0)
        unrealized_pnl = ((current_price - self.avg_entry_price) / self.avg_entry_price
            if self.shares_held > self.EPS and self.avg_entry_price > 0
            else 0.0)
        unrealized_pnl = float(np.clip(unrealized_pnl, -1.0, 2.0))
        return np.array([position_ratio, unrealized_pnl], dtype=np.float32)

    def _get_observation(self):
        start = self.current_step - self.window_size
        window_flat = self.X[start : self.current_step].flatten()
        portfolio_state = self._get_portfolio_state()
        return np.concatenate([window_flat, portfolio_state]).astype(np.float32)