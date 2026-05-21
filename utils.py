from pathlib import Path
import numpy as np
import pandas as pd

DATA_PATH = Path(__file__).parent / 'data' / 'all_stocks_5yr.csv'

# Features fed to all models — all use only data available at market open.
NUMERIC_FEATURES = [
    'open_gap',        # overnight gap vs previous close
    'prev_close', 'prev_high', 'prev_low', 'prev_volume',
    'prev_return',     # previous day's return
    'ma_5', 'ma_10', 'ma_20',
    'close_ma5_ratio', 'close_ma20_ratio',   # momentum signals
    'rsi_14',          # 14-day RSI (lagged)
    'volatility_5',    # 5-day historical volatility
    'bb_position',     # Bollinger Band %B
]
CATEGORICAL_FEATURES = ['Name']
TARGET = 'Movement'


def _compute_rsi(series, window=14):
    delta = series.diff()
    gain = delta.clip(lower=0).rolling(window).mean()
    loss = (-delta.clip(upper=0)).rolling(window).mean()
    return 100 - 100 / (1 + gain / (loss + 1e-10))


def load_and_prepare_data(data_path=DATA_PATH):
    """
    Load the S&P 500 dataset and engineer features for intraday direction prediction.

    Target: Movement = 1 if Close > Open (stock ends higher than it opened), else 0.

    All features are derived from data available BEFORE the close of the prediction day
    (previous-day OHLCV and rolling indicators lagged by 1 day, plus today's opening price).
    This design prevents look-ahead bias / data leakage.
    """
    df = pd.read_csv(data_path, parse_dates=['Date'])
    df = df.sort_values(['Name', 'Date']).reset_index(drop=True)

    df[TARGET] = (df['Close'] > df['Open']).astype(int)

    # Previous-day OHLCV — all shifted by 1 within each stock group
    df['prev_close']  = df.groupby('Name')['Close'].shift(1)
    df['prev_high']   = df.groupby('Name')['High'].shift(1)
    df['prev_low']    = df.groupby('Name')['Low'].shift(1)
    df['prev_volume'] = df.groupby('Name')['Volume'].shift(1)
    df['prev_return'] = df.groupby('Name')['Close'].transform(
        lambda x: x.pct_change().shift(1)
    )

    # Overnight gap: today's open relative to yesterday's close
    df['open_gap'] = (df['Open'] - df['prev_close']) / (df['prev_close'] + 1e-10)

    # Rolling moving averages (lagged by 1 day to avoid leakage)
    for w in [5, 10, 20]:
        df[f'ma_{w}'] = df.groupby('Name')['Close'].transform(
            lambda x: x.shift(1).rolling(w).mean()
        )

    # Price vs MA ratios (momentum signals)
    df['close_ma5_ratio']  = df['prev_close'] / (df['ma_5']  + 1e-10)
    df['close_ma20_ratio'] = df['prev_close'] / (df['ma_20'] + 1e-10)

    # 14-day RSI using lagged close prices
    df['rsi_14'] = df.groupby('Name')['Close'].transform(
        lambda x: _compute_rsi(x.shift(1))
    )

    # 5-day historical volatility
    df['volatility_5'] = df.groupby('Name')['prev_return'].transform(
        lambda x: x.rolling(5).std()
    )

    # Bollinger Band %B position
    df['bb_std'] = df.groupby('Name')['Close'].transform(
        lambda x: x.shift(1).rolling(20).std()
    )
    df['bb_position'] = (df['prev_close'] - df['ma_20']) / (2 * df['bb_std'] + 1e-10)

    return df.dropna().reset_index(drop=True)
