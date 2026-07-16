"""
模型訓練模組：使用 XGBoost 迴歸模型，跨股票通用地預測未來 N 日報酬率。

切分訓練/測試集時採用「時間切分」而非隨機切分：
取所有樣本日期中較晚的一段區間當測試集，模擬「用過去資料預測未來」的
實際使用情境，避免未來資訊滲漏到訓練集造成過度樂觀的評估結果。
"""

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error
from xgboost import XGBRegressor

try:
    from ..features.feature_engineering import FEATURE_COLUMNS, build_dataset
except ImportError:  # 直接以腳本執行或非套件方式匯入時
    import sys

    sys.path.append(str(Path(__file__).resolve().parent.parent))
    from features.feature_engineering import FEATURE_COLUMNS, build_dataset

MODEL_DIR = Path(__file__).parent
MODEL_PATH = MODEL_DIR / "model.pkl"
METADATA_PATH = MODEL_DIR / "model_metadata.json"

DEFAULT_HORIZON = 5


def time_based_split(X, y, meta, test_size=0.2):
    """依日期切分，較晚的一段時間當測試集，避免時間序列上的資訊洩漏。"""
    unique_dates = np.sort(meta["date"].unique())
    cutoff_idx = int(len(unique_dates) * (1 - test_size))
    cutoff_idx = min(max(cutoff_idx, 1), len(unique_dates) - 1)
    cutoff_date = unique_dates[cutoff_idx]

    train_mask = meta["date"].values < cutoff_date
    test_mask = ~train_mask

    return (
        X[train_mask].reset_index(drop=True),
        X[test_mask].reset_index(drop=True),
        y[train_mask].reset_index(drop=True),
        y[test_mask].reset_index(drop=True),
        pd.Timestamp(cutoff_date),
    )


def train_model(X_train, y_train):
    model = XGBRegressor(
        n_estimators=300,
        max_depth=4,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_lambda=1.0,
        random_state=42,
        objective="reg:squarederror",
    )
    model.fit(X_train, y_train)
    return model


def evaluate(model, X_test, y_test):
    preds = model.predict(X_test)
    mae = mean_absolute_error(y_test, preds)
    directional_accuracy = float(np.mean(np.sign(preds) == np.sign(y_test.values)))
    return {
        "mae": float(mae),
        "directional_accuracy": directional_accuracy,
        "n_test": int(len(y_test)),
    }


def train_and_save(raw_dir, horizon=DEFAULT_HORIZON, model_dir=MODEL_DIR, test_size=0.2):
    X, y, meta = build_dataset(raw_dir, horizon=horizon)
    X_train, X_test, y_train, y_test, cutoff_date = time_based_split(X, y, meta, test_size=test_size)

    model = train_model(X_train, y_train)
    metrics = evaluate(model, X_test, y_test)

    model_dir = Path(model_dir)
    model_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, model_dir / "model.pkl")

    metadata = {
        "feature_columns": FEATURE_COLUMNS,
        "horizon": horizon,
        "cutoff_date": str(cutoff_date.date()),
        "n_train": int(len(y_train)),
        **metrics,
    }
    with open(model_dir / "model_metadata.json", "w", encoding="utf-8") as f:
        json.dump(metadata, f, ensure_ascii=False, indent=2)

    return metadata


def load_model(model_dir=MODEL_DIR):
    model = joblib.load(Path(model_dir) / "model.pkl")
    with open(Path(model_dir) / "model_metadata.json", "r", encoding="utf-8") as f:
        metadata = json.load(f)
    return model, metadata


def predict_return(model, metadata, feature_row):
    """feature_row: 具備 FEATURE_COLUMNS 的 pandas Series（例如 latest_feature_row 的輸出）。"""
    x = feature_row[metadata["feature_columns"]].values.reshape(1, -1)
    return float(model.predict(x)[0])
