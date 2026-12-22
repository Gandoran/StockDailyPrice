import pandas as pd
import numpy as np
from scribe.dataset import load_dataset_pandas
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA


def get_processed_data(ticker="AAPL", apply_pca=True, n_components=0.95):
    df = load_dataset_pandas()
    processed = df[df["Ticker"]==ticker].copy()
    processed["Date"] = pd.to_datetime(processed["Date"])
    processed = processed.sort_values(by="Date", ascending=True).reset_index(drop=True)

    processed = clean_null(processed)
    features, r_prices = build_features(processed)
    X_train, X_test, prices_train, prices_test = split_dataset(features, r_prices)
    X_train_scaled, X_test_scaled = data_normalize(X_train, X_test)
    X_train_final, X_test_final = reduce_dim(X_train_scaled, X_test_scaled, apply_pca=apply_pca, n_components=n_components)

    return (
        X_train_final.astype(np.float32),
        prices_train.astype(np.float32),
        X_test_final.astype(np.float32),
        prices_test.astype(np.float32),
    )


def clean_null(data: pd.DataFrame) -> pd.DataFrame:
    data = data.copy()
    columns=[
        "Asset Turnover", "Current Ratio", "Days Sales In Receivables",
        "Debt/Equity Ratio", "EBIT Margin", "EBITDA Margin", "Gross Margin",
        "Inventory Turnover Ratio", "Long-term Debt / Capital",
        "Net Profit Margin", "Operating Margin", "Pre-Tax Profit Margin",
        "ROA - Return On Assets", "ROE - Return On Equity",
        "Receiveable Turnover", "Return On Tangible Equity"
    ]
    data[columns] = data[columns].ffill()
    data = data.replace([np.inf, -np.inf], np.nan).dropna().reset_index(drop=True)
    return data

def build_features(data: pd.DataFrame):
    data = data.copy()

    data["Daily_Return"] = data["Close"].pct_change()
    data["Intraday_Spread"] = (data["Close"] - data["Open"]) / data["Open"]
    data["Volume_Change"] = data["Volume"].pct_change()
    data["MA_5_Return"] = data["Daily_Return"].rolling(window=5).mean()
    data["MA_20_Return"] = data["Daily_Return"].rolling(window=20).mean()
    
    data = data.replace([np.inf, -np.inf], np.nan).dropna().reset_index(drop=True)
    
    real_prices = data["Close"].values
    
    cols_to_drop = ["Ticker", "Date", "Open", "Close", "Volume", "year", "quarter"]
    features_df = data.drop(columns=cols_to_drop)
    
    return features_df, real_prices

def split_dataset(feature: pd.DataFrame, prices: np.ndarray):
    X_train, X_test, y_train, y_test = train_test_split(feature, prices, test_size=0.2, shuffle=False, random_state=42)
    return X_train, X_test, y_train, y_test

def data_normalize(X_train:pd.DataFrame, X_test:pd.DataFrame):
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    return X_train_scaled, X_test_scaled

def reduce_dim(X_train:np.ndarray, X_test:np.ndarray, apply_pca=True, n_components=0.95) -> pd.DataFrame:
    if apply_pca:
        pca = PCA(n_components=n_components)
        X_train_reduced = pca.fit_transform(X_train)
        X_test_reduced = pca.transform(X_test)
        return X_train_reduced, X_test_reduced

    return X_train, X_test