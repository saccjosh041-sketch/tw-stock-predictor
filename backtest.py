"""
獨立回測腳本：重建與訓練時相同的時間切分測試集，載入已訓練模型，
輸出整體 MAE、方向準確率，以及各檔個股的方向準確率明細。

用法：
  python backtest.py
"""

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error

from data.download import RAW_DIR
from features.feature_engineering import build_dataset
from models.train_model import load_model, time_based_split


def main():
    model, metadata = load_model()
    horizon = metadata["horizon"]
    print(f"已載入模型，預測目標為未來 {horizon} 個交易日報酬率\n")

    X, y, meta = build_dataset(RAW_DIR, horizon=horizon)
    _, X_test, _, y_test, cutoff_date = time_based_split(X, y, meta, test_size=0.2)
    test_meta = meta[meta["date"].values >= np.datetime64(cutoff_date)].reset_index(drop=True)

    preds = model.predict(X_test)
    mae = mean_absolute_error(y_test, preds)
    directional_accuracy = float(np.mean(np.sign(preds) == np.sign(y_test.values)))

    print(f"測試集切分日期：{cutoff_date.date()}")
    print(f"測試樣本數：{len(y_test)}")
    print(f"整體 MAE：{mae:.4f}")
    print(f"整體方向準確率：{directional_accuracy:.2%}\n")

    report = test_meta.copy()
    report["actual"] = y_test.values
    report["predicted"] = preds
    report["correct_direction"] = np.sign(report["predicted"]) == np.sign(report["actual"])

    per_stock = (
        report.groupby("stock_no")
        .agg(
            n=("actual", "size"),
            mae=("actual", lambda s: mean_absolute_error(s, report.loc[s.index, "predicted"])),
            directional_accuracy=("correct_direction", "mean"),
        )
        .sort_values("directional_accuracy", ascending=False)
    )
    print("各股方向準確率明細：")
    with pd.option_context("display.float_format", "{:.4f}".format):
        print(per_stock)


if __name__ == "__main__":
    main()
