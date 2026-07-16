"""
訓練流程總入口。

執行順序：
  1. 下載（或沿用已下載的）TWSE 歷史日K到 data/raw
  2. 建立特徵資料集
  3. 訓練 XGBoost 迴歸模型並儲存到 models/model.pkl

用法：
  python train.py                # 使用預設 30 檔個股、3 年歷史、5 日報酬預測
  python train.py --refresh      # 強制重新下載歷史資料
  python train.py --years 5 --horizon 10
"""

import argparse
from datetime import date

from data.download import RAW_DIR, download_all
from data.stock_list import get_stock_codes
from models.train_model import DEFAULT_HORIZON, train_and_save


def main():
    parser = argparse.ArgumentParser(description="訓練台股動能預測模型")
    parser.add_argument("--years", type=int, default=3, help="下載歷史資料的回溯年數")
    parser.add_argument("--horizon", type=int, default=DEFAULT_HORIZON, help="預測未來幾個交易日的報酬率")
    parser.add_argument("--refresh", action="store_true", help="即使本地已有資料，仍強制重新下載")
    parser.add_argument("--sleep", type=float, default=0.8, help="TWSE 下載每次請求間隔秒數")
    args = parser.parse_args()

    stock_codes = get_stock_codes()
    existing = {p.stem for p in RAW_DIR.glob("*.csv")}
    missing = [c for c in stock_codes if c not in existing]

    if args.refresh or missing:
        to_download = stock_codes if args.refresh else missing
        print(f"=== 步驟 1/2：下載歷史日K（{len(to_download)} 檔）===")
        end_date = date.today()
        start_date = date(end_date.year - args.years, end_date.month, 1)
        download_all(to_download, start_date, end_date, sleep_sec=args.sleep)
    else:
        print("=== 步驟 1/2：本地已有全部個股資料，略過下載（可用 --refresh 強制重新下載）===")

    print("=== 步驟 2/2：建立特徵並訓練模型 ===")
    metadata = train_and_save(RAW_DIR, horizon=args.horizon)

    print("\n訓練完成，模型已儲存至 models/model.pkl")
    print(f"  預測目標：未來 {metadata['horizon']} 個交易日報酬率")
    print(f"  訓練樣本數：{metadata['n_train']}　測試樣本數：{metadata['n_test']}")
    print(f"  測試集切分日期：{metadata['cutoff_date']}")
    print(f"  測試集 MAE：{metadata['mae']:.4f}")
    print(f"  測試集方向準確率：{metadata['directional_accuracy']:.2%}")


if __name__ == "__main__":
    main()
