"""用 Yahoo 的真實期貨報價(NQ=F、ES=F、YM=F)檢查 Dukascopy 指數報價(CFD)算出來的結果可不可信。

Yahoo 只給最近約 730 天的 1 小時 K、60 天的 5 分 K,所以只能比對近兩年:
  1. 隔夜報酬:美東 18:00 開盤 → 隔天 09:00(1 小時 K),期貨 vs CFD 同一段時間。
  2. 現貨時段每 30 分鐘報酬的相關係數(近 60 天 5 分 K)。
輸出 results/verify_futures.csv 與 log。只能在 GitHub Actions 上跑(這台主機連不到 Yahoo)。
"""
import os

import numpy as np
import pandas as pd
import yfinance as yf

import backtest_orb as bo
from path_research import MARKETS, DATA

PAIRS = {"NQ": "NQ=F", "ES": "ES=F", "YM": "YM=F"}
ET = "America/New_York"


def yahoo(tk, interval, period):
    df = yf.download(tk, period=period, interval=interval, progress=False, auto_adjust=False)
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df.columns = [c.lower() for c in df.columns]
    df.index = (df.index.tz_localize("UTC") if df.index.tz is None else df.index).tz_convert(ET)
    return df[["open", "high", "low", "close"]].dropna()


def overnight(df, entry_hhmm="18:00", exit_hhmm="09:00"):
    """每個夜盤:18:00 那根 K 的開盤 → 隔天 09:00 之前最後一根 K 的收盤。以夜盤結束的日期為 key。"""
    s = df.copy()
    s.index = s.index + pd.Timedelta(hours=6)
    m = s.index.hour * 60 + s.index.minute
    eh, em = map(int, entry_hhmm.split(":"))
    xh, xm = map(int, exit_hhmm.split(":"))
    lo, hi = ((eh + 6) % 24) * 60 + em, (xh + 6) * 60 + xm
    s = s[(m >= lo) & (m < hi)]
    g = s.groupby(s.index.date)
    first = g["open"].first()
    last = g["close"].last()
    start_ok = g.apply(lambda x: (x.index[0].hour * 60 + x.index[0].minute) == lo)
    r = (last / first - 1)[start_ok]
    r.index = pd.to_datetime(r.index)
    return r


def main():
    rows = []
    for mk, tk in PAIRS.items():
        path = os.path.join(DATA, MARKETS[mk]["file"])
        if not os.path.exists(path):
            print(mk, "沒有 CFD 資料,略過")
            continue
        cfd = bo.load_csv(path)
        try:
            fut_h = yahoo(tk, "1h", "730d")
        except Exception as e:  # noqa: BLE001
            print(mk, "Yahoo 1h 失敗", e)
            continue
        print(mk, "期貨 1h", len(fut_h), fut_h.index.min(), fut_h.index.max())
        cfd_h = cfd.resample("1h").agg({"open": "first", "high": "max", "low": "min", "close": "last"}).dropna()
        rf, rc = overnight(fut_h), overnight(cfd_h)
        both = rf.index.intersection(rc.index)
        rf, rc = rf.loc[both], rc.loc[both]
        row = dict(market=mk, test="overnight 18:00-09:00", n=len(both),
                   fut_mean_bp=round(float(rf.mean() * 1e4), 2), cfd_mean_bp=round(float(rc.mean() * 1e4), 2),
                   fut_sharpe=round(float(rf.mean() / rf.std() * np.sqrt(252)), 2),
                   cfd_sharpe=round(float(rc.mean() / rc.std() * np.sqrt(252)), 2),
                   corr=round(float(np.corrcoef(rf, rc)[0, 1]), 3),
                   mean_abs_diff_bp=round(float((rf - rc).abs().mean() * 1e4), 2))
        yrs = pd.DataFrame({"fut": rf, "cfd": rc}).groupby(both.year).mean().mul(1e4).round(2)
        print(row)
        print(yrs.to_string())
        rows.append(row)
        try:
            fut5 = yahoo(tk, "5m", "60d")
        except Exception as e:  # noqa: BLE001
            print(mk, "Yahoo 5m 失敗", e)
            continue
        def rth30(df):
            t = df.between_time("09:30", "15:55")
            return t["close"].resample("30min").last().pct_change().dropna()
        a, b = rth30(fut5), rth30(cfd)
        both = a.index.intersection(b.index)
        rows.append(dict(market=mk, test="RTH 30min returns (60d)", n=len(both),
                         corr=round(float(np.corrcoef(a.loc[both], b.loc[both])[0, 1]), 3),
                         mean_abs_diff_bp=round(float((a.loc[both] - b.loc[both]).abs().mean() * 1e4), 2)))
        print(rows[-1])
    pd.DataFrame(rows).to_csv(os.path.join(bo.RESULTS, "verify_futures.csv"), index=False)


if __name__ == "__main__":
    main()
