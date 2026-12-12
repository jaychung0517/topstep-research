"""
下載 Dukascopy 免費公開的 1 分 K(不需帳號),轉成 5 分 K CSV 給 backtest_orb.py 用。
預設商品 USATECHIDXUSD = 那斯達克 100 指數 CFD(跟 NQ/MNQ 期貨走勢幾乎一樣,但價位有基差,
不含期貨轉倉跳動)。這台雲端主機連不到 Dukascopy,要在 GitHub Actions 上跑。

python3 dukascopy_download.py --symbol USATECHIDXUSD --start 2019-01-01 --end 2026-12-11 --out ../data/NDX_5m.csv
"""
import argparse
import lzma
import struct
import time
import urllib.request
from datetime import date, timedelta
import numpy as np
import pandas as pd

URL = "https://datafeed.dukascopy.com/datafeed/{sym}/{y}/{m:02d}/{d:02d}/BID_candles_min_1.bi5"


def fetch_day(sym, day, retries=4):
    url = URL.format(sym=sym, y=day.year, m=day.month - 1, d=day.day)
    for k in range(retries):
        try:
            with urllib.request.urlopen(url, timeout=30) as r:
                raw = r.read()
            if not raw:
                return None
            data = lzma.decompress(raw)
            rec = np.array(list(struct.iter_unpack(">IIIIIf", data)), dtype=float)
            return rec
        except Exception as e:  # 404 = 假日沒資料
            if "404" in str(e):
                return None
            time.sleep(2 * (k + 1))
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--symbol", default="USATECHIDXUSD")
    ap.add_argument("--start", default="2019-01-01")
    ap.add_argument("--end", default=str(date.today()))
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    d, end = date.fromisoformat(a.start), date.fromisoformat(a.end)
    days = []
    while d <= end:
        if d.weekday() < 5:
            days.append(d)
        d += timedelta(days=1)
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(max_workers=8) as ex:
        recs = list(ex.map(lambda x: fetch_day(a.symbol, x), days))
    missing = sum(r is None for r in recs)
    print("交易日", len(days), "沒資料(假日或下載失敗)", missing)
    frames = []
    for d, rec in zip(days, recs):
        if True:
            if rec is not None and len(rec):
                base = pd.Timestamp(d, tz="UTC")
                t = base + pd.to_timedelta(rec[:, 0], unit="s")
                px = rec[:, 1:5]
                scale = 10 ** round(np.log10(np.median(px) / 15000)) if np.median(px) > 0 else 1
                px = px / scale
                # 欄位順序是 open, close, low, high;用 max/min 再保險一次
                o, c = px[:, 0], px[:, 1]
                h, l = px.max(axis=1), px.min(axis=1)
                frames.append(pd.DataFrame(dict(open=o, high=h, low=l, close=c), index=t))
    m1 = pd.concat(frames).sort_index()
    m1 = m1[~m1.index.duplicated()]
    m5 = m1.resample("5min", label="left", closed="left").agg(
        dict(open="first", high="max", low="min", close="last")).dropna()
    m5.insert(0, "time", (m5.index.astype("int64") // 10**9))
    m5.to_csv(a.out, index=False)
    print("1 分 K 筆數", len(m1), "5 分 K 筆數", len(m5), m5.index.min(), m5.index.max(),
          "價格範圍", round(m5.close.min(), 1), round(m5.close.max(), 1))


if __name__ == "__main__":
    main()
