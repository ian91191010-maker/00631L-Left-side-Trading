# -*- coding: utf-8 -*-
"""加權指數 200 日線濾網，以及「N 值或 200 日線」合併訊號（網頁 app.py 使用）。

規則
- 指數狀態：加權指數收盤 > 200 日均線 → 1（看多）；< 均線 → 0（看空）；等於 → 維持前一天；
  均線還沒形成（不足 200 天）→ 0。均線算在「加權指數」上，不是算在 00631L 上。
- 合併訊號（Target）＝ F0（台指期收盤 > 當月轉折 N）或指數狀態，任一看多就持有，兩個都看空才空手。
  成交方式不變：收盤後判定，下一個交易日 00631L 開盤成交。

回測（2014-10-31～2026-11-26，手續費 3 折、無滑價）：總報酬 3,770%、年化 35.4%、最大回撤 -40.9%。
"""
import numpy as np
import pandas as pd

MA_DAYS = 200


def ma_state(close, n=MA_DAYS):
    """回傳 (狀態 1／0, n 日均線)。兩個 Series 的索引都跟 close 一樣。"""
    ma = close.rolling(n).mean()
    c, m = close.to_numpy(float), ma.to_numpy(float)
    out, cur = np.zeros(len(c)), 0.0
    for i in range(len(c)):
        if np.isnan(m[i]):
            cur = 0.0
        elif c[i] > m[i]:
            cur = 1.0
        elif c[i] < m[i]:
            cur = 0.0
        out[i] = cur
    return pd.Series(out, index=close.index), ma


def combine(sig, taiex, n=MA_DAYS):
    """sig＝bt.f0.compute_f0 的結果（以台指期交易日為索引）；taiex＝加權指數日 K。

    回傳 sig 的複本，另外加上：
      F0       原本的轉折訊號（1／0）
      IdxClose 加權指數收盤
      MA200    加權指數 200 日均線
      IdxState 指數狀態（1／0）
      IdxGap   指數距離均線的百分比
      IdxO／IdxH／IdxL／IdxC  加權指數當天的開高低收（只給圖表用；指數還沒更新的日子是空值，不沿用前一天）
    並把 Target 換成「F0 或 IdxState」。指數資料比台指期晚更新時，沿用指數最後一天的狀態（網頁會標示暫定）。
    """
    close = taiex["Close"]
    state, ma = ma_state(close, n)
    both = close.index.union(sig.index)

    def on_sig(s):
        return s.reindex(both).ffill().reindex(sig.index)

    out = sig.copy()
    out["F0"] = sig["Target"]
    out["IdxClose"] = on_sig(close)
    out["MA200"] = on_sig(ma)
    out["IdxState"] = on_sig(state).fillna(0.0)
    out["IdxGap"] = (out["IdxClose"] / out["MA200"] - 1) * 100
    for col, k in (("Open", "IdxO"), ("High", "IdxH"), ("Low", "IdxL"), ("Close", "IdxC")):
        out[k] = (taiex[col] if col in taiex else close).reindex(sig.index)
    out["Target"] = np.maximum(out["F0"], out["IdxState"])
    return out


def index_is_current(sig, taiex):
    """加權指數是否已有台指期最後一個交易日的收盤（沒有的話，今天的合併訊號是暫定的）。"""
    return len(taiex) > 0 and taiex.index[-1] >= sig.index[-1]
