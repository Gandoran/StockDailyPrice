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