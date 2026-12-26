import numpy as np
import pandas as pd

FUNDAMENTAL_COLS = [
    "Asset Turnover", "Current Ratio", "Days Sales In Receivables",
    "Debt/Equity Ratio", "EBIT Margin", "EBITDA Margin", "Gross Margin",
    "Inventory Turnover Ratio", "Long-term Debt / Capital",
    "Net Profit Margin", "Operating Margin", "Pre-Tax Profit Margin",
    "ROA - Return On Assets", "ROE - Return On Equity",
    "Receiveable Turnover", "Return On Tangible Equity"
]

def clean_null(data: pd.DataFrame) -> pd.DataFrame:
    data = data.copy()
    data[FUNDAMENTAL_COLS] = data[FUNDAMENTAL_COLS].ffill()
    data = data.replace([np.inf, -np.inf], np.nan).dropna().reset_index(drop=True)
    return data

# misura la forza recente (14 giorni di un titolo) in base se è salito/sceso molto in fretta
def _compute_rsi(close: pd.Series, window: int = 14) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0).rolling(window=window).mean()
    loss = (-delta.clip(upper=0)).rolling(window=window).mean()
    rs = gain / loss.replace(0, np.nan)
    rsi = 100 - (100 / (1 + rs))
    return rsi / 100.0


def build_features(data: pd.DataFrame, include_fundamentals: bool = False):
    data = data.copy()
    #variazione percentuale tra chiusura di oggi e ieri
    data["Daily_Return"] = data["Close"].pct_change()
    #differenza percentuale tra chiusura e apertura stesso giorno
    data["Intraday_Spread"] = (data["Close"] - data["Open"]) / data["Open"]
    #variazione del numero di azioni scambiate rispetto a ieri, in scala logaritmica (per evitare che un giorno anomalo
    #diventi outlier) volume alto indica movimento forte
    volume_ratio = (data["Volume"] / data["Volume"].shift(1)).replace([np.inf, -np.inf], np.nan)
    data["Log_Volume_Change"] = np.log(volume_ratio.clip(lower=1e-6))
    #media rendimenti ultimi 5 e 20 giorni
    data["MA_5_Return"] = data["Daily_Return"].rolling(window=5).mean()
    data["MA_20_Return"] = data["Daily_Return"].rolling(window=20).mean()
    #deviazione stnadard rendimenti 20 giorni (+ alto = + oscillazione)
    data["Volatility_20"] = data["Daily_Return"].rolling(window=20).std()
    #distanza percentuale prezzo di oggi e sua media ultimi 20 giorni
    sma_20 = data["Close"].rolling(window=20).mean()
    data["Dist_SMA_20"] = (data["Close"] / sma_20) - 1.0
    #oscillatore forza relativo a 14 giorni
    data["RSI_14"] = _compute_rsi(data["Close"], window=14)
    data = data.replace([np.inf, -np.inf], np.nan).dropna().reset_index(drop=True)
    real_prices = data["Close"].values
    cols_to_drop = ["Ticker", "Date", "Open", "Close", "Volume", "year", "quarter"]
    if not include_fundamentals: cols_to_drop.extend(FUNDAMENTAL_COLS)
    features_df = data.drop(columns=cols_to_drop)
    return features_df, real_prices