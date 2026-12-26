import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

from scribe.dataset import load_dataset_pandas
from scribe.features import build_features, clean_null

def get_processed_splits( ticker="AAPL", apply_pca=True, n_components=0.95, df=None, include_fundamentals=True, val_size=0.15, test_size=0.15, window_size=10):
    if df is None: df = load_dataset_pandas()

    processed = df[df["Ticker"] == ticker].copy()
    processed["Date"] = pd.to_datetime(processed["Date"])
    processed = processed.sort_values(by="Date", ascending=True).reset_index(drop=True)

    processed = clean_null(processed)
    features, r_prices = build_features(processed, include_fundamentals=include_fundamentals)
    X_train, X_val, X_test, p_train, p_val, p_test = split_dataset(features, r_prices, val_size=val_size, test_size=test_size)
    X_train_s, X_val_s, X_test_s = data_normalize(X_train, X_val, X_test)
    X_train_f, X_val_f, X_test_f = reduce_dim(X_train_s, X_val_s, X_test_s, apply_pca=apply_pca, n_components=n_components)

    X_val_out, p_val_out = _prepend_context(X_train_f, p_train, X_val_f, p_val, window_size)
    X_train_val = np.concatenate([X_train_f, X_val_f], axis=0)
    p_train_val = np.concatenate([p_train, p_val], axis=0)
    X_test_out, p_test_out = _prepend_context(X_train_val, p_train_val, X_test_f, p_test, window_size)

    return (
        X_train_f.astype(np.float32),
        p_train.astype(np.float32),
        X_val_out.astype(np.float32),
        p_val_out.astype(np.float32),
        X_test_out.astype(np.float32),
        p_test_out.astype(np.float32)
    )


def split_dataset(features: pd.DataFrame, prices: np.ndarray, val_size: float = 0.15, test_size: float = 0.15):
    n = len(features)
    train_end = int(n * (1.0 - val_size - test_size))
    val_end = int(n * (1.0 - test_size))
    return (
        features.iloc[:train_end],
        features.iloc[train_end:val_end],
        features.iloc[val_end:],
        prices[:train_end],
        prices[train_end:val_end],
        prices[val_end:]
    )

def data_normalize(X_train: pd.DataFrame, X_val: pd.DataFrame, X_test: pd.DataFrame, clip_value: float = 5.0):
    scaler = StandardScaler()
    X_train_scaled = np.clip(scaler.fit_transform(X_train), -clip_value, clip_value)
    X_val_scaled = np.clip(scaler.transform(X_val), -clip_value, clip_value)
    X_test_scaled = np.clip(scaler.transform(X_test), -clip_value, clip_value)
    return X_train_scaled, X_val_scaled, X_test_scaled


def reduce_dim(X_train: np.ndarray, X_val: np.ndarray, X_test: np.ndarray, apply_pca: bool = True, n_components=0.95) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if apply_pca:
        pca = PCA(n_components=n_components)
        return pca.fit_transform(X_train), pca.transform(X_val), pca.transform(X_test)
    return X_train, X_val, X_test

def _prepend_context(X_prev, p_prev, X_curr, p_curr, window_size):
    if window_size <= 0: return X_curr, p_curr
    X_out = np.concatenate([X_prev[-window_size:], X_curr], axis=0)
    p_out = np.concatenate([p_prev[-window_size:], p_curr], axis=0)
    return X_out, p_out