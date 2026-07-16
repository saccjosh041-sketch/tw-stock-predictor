"""
Streamlit 網頁應用：輸入股票代號/名稱 -> 顯示近即時報價 -> 模型預測後續漲跌幅。

啟動方式：streamlit run app.py
"""

import streamlit as st

from data.stock_list import DEFAULT_STOCKS, resolve_stock_code
from data_live.live_quote import LiveQuoteError, get_live_quote
from models.train_model import MODEL_PATH, load_model, predict_return

st.set_page_config(page_title="台股動能預測", page_icon="📈")

SOURCE_LABELS = {
    "yfinance": "yfinance（近即時，約 15-20 分鐘延遲）",
    "yahoo_scrape_fallback": "Yahoo奇摩股市網頁備援（yfinance 無法取得資料時啟用）",
}


@st.cache_resource
def get_model():
    return load_model()


st.title("📈 台股動能預測模型")
st.caption("傳統機器學習模型（XGBoost），非 AI/LLM 應用，僅供研究與教育用途，不構成投資建議。")

if not MODEL_PATH.exists():
    st.error("尚未找到已訓練的模型，請先在終端機執行 `python train.py` 完成訓練。")
    st.stop()

user_input = st.text_input("輸入股票代號或名稱（例如 2330 或 台積電）", "")

if st.button("查詢並預測") and user_input:
    stock_code = resolve_stock_code(user_input)
    if stock_code is None:
        st.error("找不到對應的股票代號，請直接輸入 4 位數股票代號（例如 2330）。")
        st.stop()

    with st.spinner(f"正在查詢 {stock_code} 的即時報價..."):
        try:
            quote = get_live_quote(stock_code)
        except LiveQuoteError as exc:
            st.error(f"無法取得報價：{exc}")
            st.stop()
        except Exception as exc:  # noqa: BLE001 - 對任何未預期的抓取錯誤都友善提示
            st.error(f"查詢過程發生非預期錯誤：{exc}")
            st.stop()

    source_label = SOURCE_LABELS.get(quote["source"], quote["source"])
    if quote["source"] == "yahoo_scrape_fallback":
        st.warning(f"目前資料源：{source_label}")
    else:
        st.info(f"目前資料源：{source_label}")

    col1, col2, col3 = st.columns(3)
    col1.metric("最新成交價", f"{quote['price']:.2f}")
    col2.metric(
        "漲跌",
        f"{quote['change']:+.2f}",
        f"{quote['change_pct']:+.2f}%" if quote["change_pct"] is not None else None,
    )
    col3.metric("前一交易日收盤", f"{quote['previous_close']:.2f}")
    st.caption(f"報價時間：{quote['as_of']}")

    st.divider()

    if quote["feature_row"] is None:
        st.warning("目前可取得的歷史資料不足，無法計算完整技術指標，暫不提供預測。")
    else:
        model, metadata = get_model()
        predicted_return = predict_return(model, metadata, quote["feature_row"])
        horizon = metadata["horizon"]

        st.subheader(f"模型預測：未來 {horizon} 個交易日累積報酬率")
        direction = "📈 上漲" if predicted_return >= 0 else "📉 下跌"
        st.metric(f"{direction}預測幅度", f"{predicted_return * 100:+.2f}%")

        st.caption(
            f"模型於測試集上的平均絕對誤差 (MAE) 約 {metadata['mae']:.4f}，"
            f"方向準確率約 {metadata['directional_accuracy']:.1%}（僅供參考模型品質，非個股保證）。"
        )

    st.divider()
    st.caption(
        "⚠️ 免責聲明：本工具僅為技術展示與研究教育用途，報價存在延遲，"
        "模型預測為統計估計、不保證準確，不構成任何投資建議，投資請自行審慎判斷並承擔風險。"
    )

with st.expander("目前模型訓練所使用的預設個股清單"):
    st.table({"代號": [c for c, _ in DEFAULT_STOCKS], "名稱": [n for _, n in DEFAULT_STOCKS]})
