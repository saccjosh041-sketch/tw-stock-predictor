"""
即時報價模組。

主要資料源：yfinance（免金鑰，價格約有 15-20 分鐘延遲）。
備援方案（非主要資料源）：當 yfinance 抓不到資料時，直接對
tw.stock.yahoo.com 個股頁面發送請求，從頁面內嵌的報價資料中
以正則擷取目前成交價與昨收價。此路徑僅在主要資料源失敗時才會啟用，
使用前會加入延遲並附上瀏覽器 User-Agent，避免高頻請求對 Yahoo 站台
造成負擔；頁面結構如未來改版可能導致解析失敗，屬預期中的風險。

備援模式下，技術指標所需的歷史資料改向 TWSE 官方 API 取得
（與 data/download.py 訓練資料同一來源，任何股票代號皆可查詢），
再把爬蟲取得的當日報價併入歷史資料的最後一列，讓模型在備援模式下
仍能算出完整的技術指標並給出預測。
"""

import re
import time
from datetime import date, timedelta
from pathlib import Path

import pandas as pd
import requests
import yfinance as yf

try:
    from ..data.download import download_history
    from ..features.feature_engineering import MIN_HISTORY_DAYS, latest_feature_row
except ImportError:  # 直接以腳本執行或非套件方式匯入時
    import sys

    sys.path.append(str(Path(__file__).resolve().parent.parent))
    from data.download import download_history
    from features.feature_engineering import MIN_HISTORY_DAYS, latest_feature_row

YAHOO_TW_QUOTE_URL = "https://tw.stock.yahoo.com/quote/{code}.TW"
FALLBACK_SLEEP_SEC = 1.5  # 備援爬蟲禮貌延遲，避免高頻請求
HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0 Safari/537.36"
    )
}


class LiveQuoteError(Exception):
    """即時報價（含備援方案）皆無法取得資料時拋出。"""


def _history_from_yfinance(stock_no, period="6mo"):
    """嘗試上市 (.TW) 與上櫃 (.TWO) 兩種代號後綴。"""
    for suffix in (".TW", ".TWO"):
        try:
            hist = yf.Ticker(f"{stock_no}{suffix}").history(period=period, interval="1d")
        except Exception:
            continue
        if hist is not None and not hist.empty:
            hist = hist.reset_index().rename(
                columns={
                    "Date": "date",
                    "Open": "open",
                    "High": "high",
                    "Low": "low",
                    "Close": "close",
                    "Volume": "volume",
                }
            )
            hist["date"] = pd.to_datetime(hist["date"]).dt.tz_localize(None)
            return hist[["date", "open", "high", "low", "close", "volume"]]
    return None


def _scrape_yahoo_quote(stock_no):
    """備援方案，非主要資料源：解析 tw.stock.yahoo.com 個股頁面內嵌的報價資料。"""
    time.sleep(FALLBACK_SLEEP_SEC)
    url = YAHOO_TW_QUOTE_URL.format(code=stock_no)
    resp = requests.get(url, headers=HEADERS, timeout=10)
    resp.raise_for_status()
    html = resp.text

    price_match = re.search(r'"regularMarketPrice":([\d.]+)', html)
    prev_close_match = re.search(r'"previousClose":"?([\d.]+)"?', html)
    time_match = re.search(r'"regularMarketTime":"([^"]+)"', html)

    if not price_match or not prev_close_match:
        raise LiveQuoteError(
            f"無法從 Yahoo奇摩股市頁面解析 {stock_no} 的報價資料（頁面結構可能已變更，或代號不存在）"
        )

    return {
        "price": float(price_match.group(1)),
        "previous_close": float(prev_close_match.group(1)),
        "as_of": time_match.group(1) if time_match else None,
    }


def _history_from_twse(stock_no, months=4):
    end = date.today()
    start = end - timedelta(days=30 * months)
    df = download_history(stock_no, start, end, sleep_sec=0.5)
    if df is None or df.empty:
        return None
    return df[["date", "open", "high", "low", "close", "volume"]].reset_index(drop=True)


def _append_fallback_quote(history_df, quote):
    """把爬蟲取得的當日報價併入官方歷史資料的最後一列，供技術指標計算使用。
    當日成交量無法從報價頁取得，以前一日成交量近似代入。"""
    last_row = history_df.iloc[-1]
    today = pd.Timestamp(date.today())
    if last_row["date"] >= today:
        return history_df

    new_row = {
        "date": today,
        "open": quote["price"],
        "high": quote["price"],
        "low": quote["price"],
        "close": quote["price"],
        "volume": last_row["volume"],
    }
    return pd.concat([history_df, pd.DataFrame([new_row])], ignore_index=True)


def get_live_quote(stock_no):
    """
    取得指定股票的近即時報價與可供模型使用的歷史特徵。

    回傳 dict:
      source        "yfinance" 或 "yahoo_scrape_fallback"（供網頁顯示目前資料源）
      price         最新成交價
      previous_close 前一交易日收盤價
      change / change_pct  漲跌與漲跌幅 (%)
      as_of         報價時間戳（字串，來源不同格式亦不同）
      feature_row   最新一列技術指標特徵，資料不足時為 None
    """
    stock_no = str(stock_no).strip()

    history = _history_from_yfinance(stock_no)
    if history is not None and len(history) >= MIN_HISTORY_DAYS:
        latest, prev = history.iloc[-1], history.iloc[-2]
        result = {
            "source": "yfinance",
            "price": float(latest["close"]),
            "previous_close": float(prev["close"]),
            "as_of": str(latest["date"]),
            "history_df": history,
        }
    else:
        twse_history = _history_from_twse(stock_no)
        if twse_history is None or twse_history.empty:
            raise LiveQuoteError(f"查無股票代號 {stock_no} 的歷史資料，請確認代號是否正確")

        quote = _scrape_yahoo_quote(stock_no)
        result = {
            "source": "yahoo_scrape_fallback",
            "price": quote["price"],
            "previous_close": quote["previous_close"],
            "as_of": quote["as_of"],
            "history_df": _append_fallback_quote(twse_history, quote),
        }

    result["change"] = result["price"] - result["previous_close"]
    result["change_pct"] = (
        (result["change"] / result["previous_close"]) * 100 if result["previous_close"] else None
    )
    result["feature_row"] = latest_feature_row(result["history_df"])
    return result
