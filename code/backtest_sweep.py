"""
備選策略 B:關鍵價位「假突破」反轉(流動性掃單 / SMC 的 liquidity sweep)
------------------------------------------------------------------------
關鍵價位:前一日美股正規時段高/低(PDH/PDL)、隔夜高/低(ONH/ONL,前一日 18:00 ET 至 09:30 ET)。
做空:09:35–11:00 ET 之間,價格先突破壓力(PDH 或 ONH),之後某根 5 分 K「收盤」又回到壓力之下
      → 下一根開盤做空;停損 = 掃單期間最高點 + 2 tick;停利 = target_R × 停損距離;11:55 ET 平倉。
做多:對稱(PDL/ONL 被跌破後收回)。一天最多一筆;停損距離 > max_stop_atr × 14日日內波幅 就不做。
成本與口數計算與 backtest_orb.py 相同。

python3 backtest_sweep.py --csv ../data/NDX_5m.csv --symbol MNQ --scan --tag NDX
"""
from __future__ import annotations
import argparse
import itertools
import json
import os
from dataclasses import dataclass
import numpy as np
import pandas as pd

import backtest_orb as bo


@dataclass
class SweepParams:
    entry_start: str = "09:35"
    entry_end: str = "11:00"
    exit_time: str = "11:55"
    target_R: float = 2.0
    max_stop_atr: float = 0.25
    use_overnight: bool = True
    use_prev_day: bool = True
    risk_usd: float = 200.0
    max_contracts: int = 20
    slip_ticks: int = 1
    buffer_ticks: int = 2


def backtest(df: pd.DataFrame, symbol: str, p: SweepParams) -> pd.DataFrame:
    spec = bo.SPECS[symbol]
    pv, tick, comm = spec["pv"], spec["tick"], spec["comm"]
    slip = p.slip_ticks * tick
    tod = df.index.strftime("%H:%M")
    rthmask = (tod >= "09:30") & (tod < "16:00")
    rth = df[rthmask]
    daily = rth.groupby(rth.index.date).agg(high=("high", "max"), low=("low", "min"))
    atr = (daily["high"] - daily["low"]).rolling(14).mean().shift(1)
    dates = list(daily.index)
    trades = []
    for k in range(1, len(dates)):
        day, prev = dates[k], dates[k - 1]
        if pd.isna(atr.get(day)):
            continue
        levels_hi, levels_lo = [], []
        if p.use_prev_day:
            levels_hi.append(daily.loc[prev, "high"])
            levels_lo.append(daily.loc[prev, "low"])
        if p.use_overnight:
            on_start = pd.Timestamp(prev).tz_localize(bo.ET) + pd.Timedelta(hours=18)
            on_end = pd.Timestamp(day).tz_localize(bo.ET) + pd.Timedelta(hours=9, minutes=30)
            on = df[(df.index >= on_start) & (df.index < on_end)]
            if len(on):
                levels_hi.append(on["high"].max())
                levels_lo.append(on["low"].min())
        if not levels_hi:
            continue
        g = rth[rth.index.date == day]
        t = g.index.strftime("%H:%M")
        side, entry_i, sweep_ext = 0, None, None
        swept_hi = {lv: None for lv in levels_hi}
        swept_lo = {lv: None for lv in levels_lo}
        for i in range(len(g)):
            if t[i] < p.entry_start:
                # 開盤第一根也記錄掃單極值
                pass
            if t[i] >= p.entry_end:
                break
            b = g.iloc[i]
            for lv in levels_hi:
                if b["high"] > lv:
                    swept_hi[lv] = max(swept_hi[lv] or -np.inf, b["high"])
                if swept_hi[lv] is not None and t[i] >= p.entry_start and b["close"] < lv:
                    side, sweep_ext, entry_i = -1, swept_hi[lv], i + 1
                    break
            if side:
                break
            for lv in levels_lo:
                if b["low"] < lv:
                    swept_lo[lv] = min(swept_lo[lv] or np.inf, b["low"])
                if swept_lo[lv] is not None and t[i] >= p.entry_start and b["close"] > lv:
                    side, sweep_ext, entry_i = 1, swept_lo[lv], i + 1
                    break
            if side:
                break
        if not side or entry_i is None or entry_i >= len(g):
            trades.append(dict(date=day, side=0, R=0.0, note="no_signal"))
            continue
        entry = g["open"].iloc[entry_i] + side * slip
        stop = sweep_ext - side * p.buffer_ticks * tick
        risk_pts = (entry - stop) * side
        if risk_pts <= 2 * tick or risk_pts > p.max_stop_atr * atr[day]:
            trades.append(dict(date=day, side=0, R=0.0, note="stop_filter"))
            continue
        n = min(int(p.risk_usd // (risk_pts * pv + comm + slip * pv)), p.max_contracts)
        if n < 1:
            trades.append(dict(date=day, side=0, R=0.0, note="risk_too_wide"))
            continue
        target = entry + side * p.target_R * risk_pts
        exit_px, how = None, None
        for j in range(entry_i, len(g)):
            b = g.iloc[j]
            hit_stop = (b["low"] <= stop) if side == 1 else (b["high"] >= stop)
            hit_tgt = (b["high"] >= target) if side == 1 else (b["low"] <= target)
            if hit_stop:
                gap = b["open"] if ((side == 1 and b["open"] < stop) or (side == -1 and b["open"] > stop)) else stop
                exit_px, how = gap - side * slip, "stop"
                break
            if hit_tgt:
                exit_px, how = target, "target"
                break
            if t[j] >= p.exit_time:
                exit_px, how = b["close"] - side * slip, "time"
                break
        if exit_px is None:
            exit_px, how = g["close"].iloc[-1] - side * slip, "eod"
        pnl = (exit_px - entry) * side * pv * n - comm * n
        trades.append(dict(date=day, side=side, entry=entry, stop=stop, target=target, exit=exit_px,
                           how=how, n=n, risk_pts=risk_pts, pnl=pnl, R=pnl / p.risk_usd, note=""))
    return pd.DataFrame(trades)


def scan(df, symbol, split=0.7):
    days = sorted(set(df.index.date))
    cut = days[int(len(days) * split)]
    ins, oos = df[df.index.date < cut], df[df.index.date >= cut]
    grid = dict(target_R=[1.0, 1.5, 2.0, 3.0], max_stop_atr=[0.15, 0.25, 0.4],
                use_overnight=[True, False])
    rows = []
    for combo in itertools.product(*grid.values()):
        p = SweepParams(**dict(zip(grid.keys(), combo)))
        si = bo.stats(backtest(ins, symbol, p), p.risk_usd)
        so = bo.stats(backtest(oos, symbol, p), p.risk_usd)
        rows.append(dict(**dict(zip(grid.keys(), combo)),
                         **{f"is_{k}": v for k, v in si.items()},
                         **{f"oos_{k}": v for k, v in so.items()}))
    return pd.DataFrame(rows).sort_values("is_exp_R_per_day", ascending=False), cut


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv")
    ap.add_argument("--symbol", default="MNQ")
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--scan", action="store_true")
    ap.add_argument("--tag")
    a = ap.parse_args()
    df = bo.synthetic() if a.synthetic else bo.load_csv(a.csv)
    tag = "sweep_" + (a.tag or ("synthetic" if a.synthetic else a.symbol))
    os.makedirs(bo.RESULTS, exist_ok=True)
    p = SweepParams()
    tr = backtest(df, a.symbol, p)
    tr.to_csv(os.path.join(bo.RESULTS, f"trades_{tag}.csv"), index=False)
    st = bo.stats(tr, p.risk_usd)
    print(json.dumps(st, ensure_ascii=False, indent=1))
    with open(os.path.join(bo.RESULTS, f"stats_{tag}.json"), "w") as f:
        json.dump(st, f, ensure_ascii=False, indent=1)
    if a.scan:
        res, cut = scan(df, a.symbol)
        res.to_csv(os.path.join(bo.RESULTS, f"scan_{tag}.csv"), index=False)
        print("OOS 起始日:", cut)
        print(res.head(10).to_string())
