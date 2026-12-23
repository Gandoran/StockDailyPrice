import numpy as np
import gymnasium as gym
from gymnasium import spaces

class TradingEnv(gym.Env):
    HOLD = 0
    BUY = 1
    SELL = 2
    EPS = 1e-6

    def __init__(self, X, prices, initial_balance=10000.0, window_size=10, fee=0.001, trade_fraction=1.0):
        super().__init__()
        self.X = X
        self.prices = prices
        self.initial_balance = initial_balance
        self.window_size = window_size
        self.fee = fee
        self.action_space = spaces.Discrete(3) #0 hold, 1 buy, 2 sell 
        self.trade_fraction = trade_fraction
        self.avg_entry_price = 0.0  
        self.observation_space = spaces.Box(low=-np.inf, high=np.inf, shape=((window_size*X.shape[1])+2,), dtype=np.float32)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.balance = float(self.initial_balance)
        self.shares_held = 0.0
        self.net_worth = float(self.initial_balance)
        self.current_step = self.window_size
        self.avg_entry_price = 0.0  
        return self._get_observation(), {"net_worth": self.net_worth}

    def step(self,action):
        prev_net_worth = self.net_worth
        current_price = self.prices[self.current_step]
        executed_action = 0
        if action == 1 and self.balance > 1e-6:
            amount_to_spend = self.balance * self.trade_fraction
            new_shares = (amount_to_spend * (1 - self.fee)) / current_price
            total_shares = self.shares_held + new_shares
            self.avg_entry_price = ((self.shares_held * self.avg_entry_price + new_shares * current_price)/ total_shares)
            self.shares_held = total_shares
            self.balance -= amount_to_spend
            executed_action = 1
        elif action == 2 and self.shares_held > 1e-6:
            shares_to_sell = self.shares_held * self.trade_fraction
            self.balance += shares_to_sell * current_price * (1 - self.fee)
            self.shares_held -= shares_to_sell
            if self.shares_held <= 1e-6:
                self.shares_held = 0.0
                self.avg_entry_price = 0.0
            executed_action = 2
        self.current_step += 1
        next_price = self.prices[self.current_step]
        self.net_worth = self.balance + (self.shares_held*next_price)
        reward = float((self.net_worth - prev_net_worth) / prev_net_worth)
        return self._get_observation(), reward, self.current_step >= len(self.prices) - 1, False, {"net_worth": self.net_worth, "step": self.current_step, "executed_action": executed_action}
    
    def _get_observation(self):
        window_flat = self.X[self.current_step - self.window_size : self.current_step].flatten()
        current_price = self.prices[self.current_step]
        position_ratio = ((self.shares_held * current_price) / self.net_worth
            if self.net_worth > 0
            else 0.0
        )
        unrealized_pnl = ((current_price - self.avg_entry_price) / self.avg_entry_price
            if self.shares_held > 1e-6 and self.avg_entry_price > 0
            else 0.0
        )
        portfolio_state = np.array([position_ratio, unrealized_pnl], dtype=np.float32)
        return np.concatenate([window_flat, portfolio_state]).astype(np.float32)