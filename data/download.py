"""
TWSE (台灣證券交易所) 官方歷史日 K 下載模組。

資料來源：https://www.twse.com.tw/exchangeReport/STOCK_DAY
完全免費、無需金鑰。此為本專案的「主要」歷史資料來源。

TWSE 此 API 一次只回傳「單一個股、單一月份」的資料，
因此下載一段期間的歷史需要逐月請求，並在每次請求之間加入
延遲，避免短時間內大量請求造成對方主機負擔或被暫時封鎖。
"""

import argparse
import time
from datetime import date
from pathlib import Path

import pandas as pd
import requests

try:
    from .stock_list import get_stock_codes
except ImportError:  # 直接以腳本執行時 (python data/download.py)
    from stock_list import get_stock_codes

TWSE_STOCK_DAY_URL = "https://www.twse.com.tw/exchangeReport/STOCK_DAY"
RAW_DIR = Path(__file__).parent / "raw"
REQUEST_SLEEP_SEC = 0.8

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0 Safari/537.36"
    )
}


def _roc_date_to_iso(roc_date_str):
    """將 '113/01/02' 這種民國年日期字串轉為 '2024-01-02'。"""
    parts = roc_date_str.strip().split("/")
    year = int(parts[0]) + 1911
    month = int(parts[1])
    day = int(parts[2])
    return f"{year:04d}-{month:02d}-{day:02d}"


def _to_number(value):
    value = value.replace(",", "").strip()
    if value in ("", "--", "X0.00", "N/A"):
        return None
    try:
        return float(value)
    except ValueError:
        return None


def fetch_month(stock_no, year, month, session=None):
    """抓取單一個股、單一月份的日 K 資料，回傳 DataFrame（無資料則回傳 None）。"""
    date_param = f"{year:04d}{month:02d}01"
    params = {"response": "json", "date": date_param, "stockNo": stock_no}
    http = session or requests
    resp = http.get(TWSE_STOCK_DAY_URL, params=params, headers=HEADERS, timeout=10)
    resp.raise_for_status()
    payload = resp.json()

    if payload.get("stat") != "OK":
        return None

    rows = []
    for row in payload["data"]:
        # TWSE 回傳 10 欄：日期,成交股數,成交金額,開盤價,最高價,最低價,收盤價,漲跌價差,成交筆數,備註
        iso_date, volume, turnover, open_, high, low, close, change, trades = row[:9]
        rows.append(
            {
                "date": _roc_date_to_iso(iso_date),
                "stock_no": stock_no,
                "volume": _to_number(volume),
                "turnover": _to_number(turnover),
                "open": _to_number(open_),
                "high": _to_number(high),
                "low": _to_number(low),
                "close": _to_number(close),
                "trades": _to_number(trades),
            }
        )
    df = pd.DataFrame(rows)
    df["date"] = pd.to_datetime(df["date"])
    return df.dropna(subset=["close"])


def _month_range(start_date, end_date):
    """逐月產生 (year, month)，包含頭尾月份。"""
    cur = date(start_date.year, start_date.month, 1)
    end = date(end_date.year, end_date.month, 1)
    while cur <= end:
        yield cur.year, cur.month
        if cur.month == 12:
            cur = date(cur.year + 1, 1, 1)
        else:
            cur = date(cur.year, cur.month + 1, 1)


def download_history(stock_no, start_date, end_date, sleep_sec=REQUEST_SLEEP_SEC, session=None):
    """下載單一個股在 [start_date, end_date] 區間內的日 K，逐月請求並合併。"""
    frames = []
    for year, month in _month_range(start_date, end_date):
        try:
            df = fetch_month(stock_no, year, month, session=session)
        except (requests.RequestException, ValueError) as exc:
            print(f"  [警告] {stock_no} {year}-{month:02d} 下載失敗：{exc}")
            df = None
        if df is not None and not df.empty:
            frames.append(df)
        time.sleep(sleep_sec)

    if not frames:
        return pd.DataFrame(
            columns=["date", "stock_no", "volume", "turnover", "open", "high", "low", "close", "trades"]
        )

    result = pd.concat(frames, ignore_index=True)
    result = result[(result["date"] >= pd.Timestamp(start_date)) & (result["date"] <= pd.Timestamp(end_date))]
    return result.sort_values("date").reset_index(drop=True)


def save_stock_csv(stock_no, df, raw_dir=RAW_DIR):
    raw_dir.mkdir(parents=True, exist_ok=True)
    path = raw_dir / f"{stock_no}.csv"
    df.to_csv(path, index=False)
    return path


def download_all(stock_codes, start_date, end_date, raw_dir=RAW_DIR, sleep_sec=REQUEST_SLEEP_SEC):
    session = requests.Session()
    for i, stock_no in enumerate(stock_codes, start=1):
        print(f"[{i}/{len(stock_codes)}] 下載 {stock_no} 歷史日K ({start_date} ~ {end_date}) ...")
        df = download_history(stock_no, start_date, end_date, sleep_sec=sleep_sec, session=session)
        if df.empty:
            print(f"  [警告] {stock_no} 沒有取得任何資料，略過")
            continue
        path = save_stock_csv(stock_no, df, raw_dir=raw_dir)
        print(f"  已儲存 {len(df)} 筆 -> {path}")


def main():
    parser = argparse.ArgumentParser(description="從 TWSE 官方 API 下載歷史日K")
    parser.add_argument("--years", type=int, default=3, help="回溯抓取的年數（預設 3 年）")
    parser.add_argument("--sleep", type=float, default=REQUEST_SLEEP_SEC, help="每次請求間隔秒數")
    args = parser.parse_args()

    end_date = date.today()
    start_date = date(end_date.year - args.years, end_date.month, 1)

    download_all(get_stock_codes(), start_date, end_date, sleep_sec=args.sleep)


if __name__ == "__main__":
    main()
