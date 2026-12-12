"""隔夜時段策略:美東 18:00(期貨夜盤開盤)進場,隔天 09:25(現貨開盤前)出場。

Topstep 的交易日是 CT 17:00 到隔天 15:10,所以「前一晚 18:00 ET 進場、隔天早上 09:25 ET 出場」
在同一個交易日內,不算留倉過夜,規則允許。
學術上股票指數的報酬大部分發生在隔夜(Kelly & Clark 2011、Lou, Polk & Skouras 2019),這裡檢查扣成本後是否還成立。

變體(前 70% 挑、後 30% 驗證):
  ON long        每天做多
  ON long trend  前一天收盤在 20 日均線之上才做多
  ON long dip    前一天現貨時段(09:30–16:00)收黑才做多
口數:1R = 過去 14 天平均「隔夜漲跌幅」× 進場價。
輸出 results/paths_ON_{MKT}.npz(天 × 186 根的權益路徑,單位 R)與 results/overnight_summary.csv。
"""
import os

import numpy as np
import pandas as pd

import backtest_orb as bo
import strategy_search as ss
from path_research import MARKETS, DATA

SHIFT = pd.Timedelta(hours=6)     # 18:00 ET → 00:00,讓一個夜盤落在同一個「日期」
NBAR = (15 * 60 + 25) // 5        # 00:00–15:25(= ET 18:00–09:25),共 185 根


def overnight_matrix(df):
    s = df.copy()
    s.index = s.index + SHIFT
    mins = s.index.hour * 60 + s.index.minute
    s = s[mins < 15 * 60 + 25]
    s["day"] = s.index.date
    s["k"] = (s.index.hour * 60 + s.index.minute) // 5
    mats = {c: s.pivot_table(index="day", columns="k", values=c) for c in ["open", "high", "low", "close"]}
    cnt = mats["close"].notna().sum(axis=1)
    keep = (cnt >= int(NBAR * 0.9)) & mats["open"][0].notna() & mats["close"].get(NBAR - 1, pd.Series(dtype=float)).notna()
    mats = {c: m.loc[keep].reindex(columns=range(NBAR)) for c, m in mats.items()}
    # 缺的 K 用前一根收盤補(高低開收都等於前收)
    C = mats["close"].ffill(axis=1)
    for c in ["open", "high", "low"]:
        mats[c] = mats[c].fillna(C.shift(1, axis=1)).fillna(C)
    mats["close"] = C
    return mats


def rth_closes(df):
    """每天現貨時段的開盤與收盤(用來做過濾)。"""
    mats, _ = ss.session_matrix(df, "09:30", "16:00")
    return pd.DataFrame({"open": mats["open"][0], "close": mats["close"][mats["close"].columns[-1]]})


def run(df, m):
    mats = overnight_matrix(df)
    O = mats["open"][0].to_numpy()
    C, H, L = mats["close"].to_numpy(), mats["high"].to_numpy(), mats["low"].to_numpy()
    days = pd.to_datetime(mats["close"].index)
    ret = C[:, -1] / O - 1
    avg = pd.Series(np.abs(ret)).rolling(14, min_periods=10).mean().shift(1).to_numpy()
    rth = rth_closes(df)
    rth.index = pd.to_datetime(rth.index)
    # 夜盤日期 D 的「前一天」現貨資料 = D 之前最近的一個現貨交易日
    pos_prev = rth.index.searchsorted(days) - 1
    ok_prev = pos_prev >= 0
    prev_close = np.where(ok_prev, rth["close"].to_numpy()[np.clip(pos_prev, 0, None)], np.nan)
    prev_open = np.where(ok_prev, rth["open"].to_numpy()[np.clip(pos_prev, 0, None)], np.nan)
    gapdays = np.where(ok_prev, (days - rth.index[np.clip(pos_prev, 0, None)]).days, 99)
    sma20 = rth["close"].rolling(20).mean().to_numpy()
    prev_sma = np.where(ok_prev, sma20[np.clip(pos_prev, 0, None)], np.nan)
    valid = np.isfinite(avg) & (avg > 0) & ok_prev & (gapdays <= 4) & np.isfinite(prev_sma)
    rules = {
        "ON long": np.ones(len(O), dtype=bool),
        "ON long trend": prev_close > prev_sma,
        "ON long dip": prev_close < prev_open,
    }
    slip = m["tick"]
    out = {}
    for label, want in rules.items():
        ce = np.zeros_like(C)
        we = np.zeros_like(C)
        R = np.full(len(O), np.nan)
        for d in np.where(valid)[0]:
            if not want[d]:
                R[d] = 0.0
                continue
            n = ss.RISK / (O[d] * avg[d] * m["pv"])
            k = m["pv"] * n / ss.RISK
            cost = m["comm"] * n / ss.RISK
            entry = O[d] + slip
            ce[d] = (C[d] - slip - entry) * k - cost
            we[d] = np.minimum((L[d] - slip - entry) * k - cost, ce[d])
            R[d] = ce[d, -1]
        out[label] = (ce, we, R)
    return days, valid, out


def main():
    rows = []
    for name in ["NQ", "ES", "YM", "RTY"]:
        m = MARKETS[name]
        path = os.path.join(DATA, m["file"])
        if not os.path.exists(path):
            print(name, "沒有資料,略過")
            continue
        df = bo.load_csv(path)
        days, valid, out = run(df, m)
        save = dict(days=np.array([int(x.strftime("%Y%m%d")) for x in days]), ok=valid)
        for label, (ce, we, R) in out.items():
            r = R[valid]
            cut = int(len(r) * 0.7)
            sh = lambda x: round(float(np.mean(x) / np.std(x) * np.sqrt(252)), 2) if np.std(x) > 0 else 0.0
            yearly = pd.Series(r, index=days[valid].year).groupby(level=0).mean().round(3).to_dict()
            rows.append(dict(market=name, strategy=label, days=len(r), traded=int((r != 0).sum()),
                             R_per_day=round(float(r.mean()), 4), sharpe=sh(r), win_days=round(float((r > 0).mean()), 3),
                             is_R=round(float(r[:cut].mean()), 4), is_sharpe=sh(r[:cut]),
                             oos_R=round(float(r[cut:].mean()), 4), oos_sharpe=sh(r[cut:]),
                             worst_R=round(float(r.min()), 2), worst_intraday_R=round(float(we[valid].min()), 2),
                             yearly=yearly))
            print(rows[-1])
            key = label.replace(" ", "_")
            save[key + "__close"] = ce.astype(np.float32)
            save[key + "__worst"] = we.astype(np.float32)
        np.savez_compressed(os.path.join(bo.RESULTS, f"paths_ON_{name}.npz"), **save)
    pd.DataFrame(rows).to_csv(os.path.join(bo.RESULTS, "overnight_summary.csv"), index=False)


if __name__ == "__main__":
    main()
