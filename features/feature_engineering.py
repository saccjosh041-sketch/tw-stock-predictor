"""
特徵工程模組。

此模組的計算邏輯同時被兩處使用：
1. models/train_model.py 建立訓練資料集
2. data_live/live_quote.py 對即時報價計算特徵以供模型推論

刻意只使用「相對」指標（報酬率、價格相對均線比例、RSI、波動度），
不使用股票代號或絕對價格/成交量水準作為特徵，
目的是讓模型能夠泛化到訓練集以外、甚至完全沒看過的個股。
"""

from pathlib import Path

import numpy as np
import pandas as pd

FEATURE_COLUMNS = [
    "ret_1d",
    "ret_5d",
    "ret_10d",
    "ret_20d",
    "price_to_ma5",
    "price_to_ma10",
    "price_to_ma20",
    "volatility_10d",
    "volatility_20d",
    "rsi_14",
    "volume_change_5d",
]

MIN_HISTORY_DAYS = 25  # 計算 20 日均線 / RSI 所需的最少歷史筆數


def _rsi(close, period=14):
    delta = close.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.rolling(period).mean()
    avg_loss = loss.rolling(period).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    rsi = 100 - (100 / (1 + rs))
    return rsi.fillna(50.0)  # 無漲跌可比時視為中性 (50)


def compute_indicators(df):
    """輸入需含 date (可未排序), close, volume 欄位，回傳附加技術指標欄位的 DataFrame。"""
    df = df.sort_values("date").reset_index(drop=True).copy()
    close = df["close"]

    df["ret_1d"] = close.pct_change(1)
    df["ret_5d"] = close.pct_change(5)
    df["ret_10d"] = close.pct_change(10)
    df["ret_20d"] = close.pct_change(20)

    ma5 = close.rolling(5).mean()
    ma10 = close.rolling(10).mean()
    ma20 = close.rolling(20).mean()
    df["price_to_ma5"] = close / ma5 - 1
    df["price_to_ma10"] = close / ma10 - 1
    df["price_to_ma20"] = close / ma20 - 1

    df["volatility_10d"] = df["ret_1d"].rolling(10).std()
    df["volatility_20d"] = df["ret_1d"].rolling(20).std()
    df["rsi_14"] = _rsi(close, 14)
    df["volume_change_5d"] = df["volume"].pct_change(5)

    return df


def build_training_frame(df, horizon=5):
    """加入未來 horizon 個交易日報酬率作為標籤 y，並丟棄特徵/標籤不完整的列。"""
    df = compute_indicators(df)
    df["future_return"] = df["close"].shift(-horizon) / df["close"] - 1
    return df.dropna(subset=FEATURE_COLUMNS + ["future_return"]).reset_index(drop=True)


def latest_feature_row(df):
    """計算指標後回傳最新一列的特徵（供即時推論使用），資料不足則回傳 None。"""
    if len(df) < MIN_HISTORY_DAYS:
        return None
    df = compute_indicators(df)
    df = df.dropna(subset=FEATURE_COLUMNS)
    if df.empty:
        return None
    return df.iloc[-1]


def build_dataset(raw_dir, horizon=5):
    """讀取 raw_dir 下所有個股 CSV，堆疊成跨股票的訓練資料集 (X, y)。"""
    raw_dir = Path(raw_dir)
    frames = []
    for csv_path in sorted(raw_dir.glob("*.csv")):
        stock_df = pd.read_csv(csv_path, parse_dates=["date"])
        if len(stock_df) < MIN_HISTORY_DAYS + horizon:
            continue
        frame = build_training_frame(stock_df, horizon=horizon)
        if not frame.empty:
            frames.append(frame)

    if not frames:
        raise ValueError(f"在 {raw_dir} 找不到足夠的歷史資料可建立訓練集，請先執行資料下載。")

    combined = pd.concat(frames, ignore_index=True)
    X = combined[FEATURE_COLUMNS].reset_index(drop=True)
    y = combined["future_return"].reset_index(drop=True)
    meta = combined[["stock_no", "date"]].reset_index(drop=True)
    return X, y, meta
