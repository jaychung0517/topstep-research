"""
紐約開盤區間突破(ORB)回測 —— MNQ / MES 微型期貨,配合 Topstep 規則
--------------------------------------------------------------------
資料:5 分鐘 K 線 CSV(TradingView「匯出圖表數據」格式即可:time,open,high,low,close[,Volume]),
     time 可為 Unix 秒數或含時區的 ISO 字串。程式會換算成紐約時間(ET)。

策略規則(一天最多一筆):
  1. 開盤區間 OR = 09:30–09:45 ET 的最高、最低(3 根 5 分 K)。
  2. 09:45–11:00 ET 之間,第一根「收盤」站上 OR 高點 → 下一根開盤做多;跌破 OR 低點 → 做空。
  3. 過濾(可選):OR 寬度要在近 14 日日內波幅(ATR)的 min_or_atr ~ max_or_atr 倍之間;
                   趨勢過濾:做多需收盤 > EMA21(5 分 K),做空需 < EMA21。
  4. 停損:OR 中點(stop_mode="mid")或 OR 另一端("opposite")。
  5. 停利:進場價 ± target_R × 停損距離;11:55 ET 收盤前未出場就平倉(台灣冬令 00:55)。
  6. 口數:floor(每筆風險金額 ÷ (停損點數 × 每點價值 + 每口成本)),至少 1 口,超過上限就不做。
  成本:手續費每口來回 $1.22(TopstepX 官方);進場與停損/時間出場各 1 tick 滑價;停利限價不計滑價。
  同一根 K 同時碰到停損與停利 → 一律當作先停損(保守)。

用法:
  python3 backtest_orb.py --csv ../data/MNQ_5m.csv --symbol MNQ
  python3 backtest_orb.py --synthetic   (只用來驗證程式,不是結果)
"""
from __future__ import annotations
import argparse
import itertools
import json
import os
from dataclasses import dataclass, asdict
from zoneinfo import ZoneInfo
import numpy as np
import pandas as pd

ET = ZoneInfo("America/New_York")
SPECS = {  # 每點價值、tick 大小、來回手續費
    "MNQ": dict(pv=2.0, tick=0.25, comm=1.22),
    "MES": dict(pv=5.0, tick=0.25, comm=1.22),
    "NQ": dict(pv=20.0, tick=0.25, comm=3.78),
    "ES": dict(pv=50.0, tick=0.25, comm=3.78),
}
HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, "..", "results")


@dataclass
class Params:
    or_minutes: int = 15
    entry_end: str = "11:00"
    exit_time: str = "11:55"
    stop_mode: str = "mid"        # mid / opposite
    target_R: float = 2.0
    trend_filter: bool = True
    min_or_atr: float = 0.0
    max_or_atr: float = 0.35
    risk_usd: float = 200.0
    max_contracts: int = 20
    slip_ticks: int = 1


def load_csv(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    df.columns = [c.strip().lower() for c in df.columns]
    t = df["time"]
    if np.issubdtype(t.dtype, np.number):
        if t.max() < 10**9:
            raise ValueError("time 欄位不是 unix 秒(值太小),資料寫檔時單位錯了,需要重新下載")
        idx = pd.to_datetime(t, unit="s", utc=True)
    else:
        idx = pd.to_datetime(t, utc=True)
    df.index = idx.dt.tz_convert(ET)
    df = df[["open", "high", "low", "close"]].astype(float).sort_index()
    return df[~df.index.duplicated()]


def synthetic(days=400, seed=1) -> pd.DataFrame:
    """隨機漫步假資料,只用來檢查程式能跑,沒有任何預測意義。"""
    rng = np.random.default_rng(seed)
    bdays = pd.bdate_range("2024-01-02", periods=days)
    rows, px = [], 17000.0
    for d in bdays:
        for k in range(78):  # 09:30–16:00
            ts = pd.Timestamp(d.date()).tz_localize(ET) + pd.Timedelta(hours=9, minutes=30 + 5 * k)
            o = px
            c = o + rng.normal(0, 12)
            h = max(o, c) + abs(rng.normal(0, 6))
            l = min(o, c) - abs(rng.normal(0, 6))
            rows.append((ts, o, h, l, c))
            px = c
    return pd.DataFrame(rows, columns=["ts", "open", "high", "low", "close"]).set_index("ts")


def backtest(df: pd.DataFrame, symbol: str, p: Params) -> pd.DataFrame:
    spec = SPECS[symbol]
    pv, tick, comm = spec["pv"], spec["tick"], spec["comm"]
    slip = p.slip_ticks * tick
    df = df.copy()
    df["ema21"] = df["close"].ewm(span=21, adjust=False).mean()
    tod = df.index.strftime("%H:%M")
    rth = df[(tod >= "09:30") & (tod < "16:00")]
    daily = rth.groupby(rth.index.date).agg(high=("high", "max"), low=("low", "min"))
    atr = (daily["high"] - daily["low"]).rolling(14).mean().shift(1)

    or_end = (pd.Timestamp("2000-01-01 09:30") + pd.Timedelta(minutes=p.or_minutes)).strftime("%H:%M")
    trades = []
    for day, g in rth.groupby(rth.index.date):
        t = g.index.strftime("%H:%M")
        orb = g[t < or_end]
        if len(orb) < max(1, p.or_minutes // 5) or pd.isna(atr.get(day)):
            continue
        orh, orl = orb["high"].max(), orb["low"].min()
        width = orh - orl
        a = atr[day]
        if not (p.min_or_atr * a <= width <= p.max_or_atr * a):
            trades.append(dict(date=day, side=0, R=0.0, note="filter_width"))
            continue
        post = g[t >= or_end]
        tp = post.index.strftime("%H:%M")
        sig_bars = post[tp < p.entry_end]
        entry_i, side = None, 0
        for i in range(len(sig_bars)):
            row = sig_bars.iloc[i]
            if row["close"] > orh and (not p.trend_filter or row["close"] > row["ema21"]):
                side = 1
            elif row["close"] < orl and (not p.trend_filter or row["close"] < row["ema21"]):
                side = -1
            if side:
                entry_i = post.index.get_loc(sig_bars.index[i]) + 1
                break
        if not side or entry_i is None or entry_i >= len(post):
            trades.append(dict(date=day, side=0, R=0.0, note="no_signal"))
            continue
        entry = post["open"].iloc[entry_i] + side * slip
        mid = (orh + orl) / 2
        stop = mid if p.stop_mode == "mid" else (orl if side == 1 else orh)
        risk_pts = (entry - stop) * side
        if risk_pts <= tick * 2:
            trades.append(dict(date=day, side=0, R=0.0, note="stop_too_close"))
            continue
        per_contract = risk_pts * pv + comm + slip * pv
        n = int(p.risk_usd // per_contract)
        if n < 1:
            trades.append(dict(date=day, side=0, R=0.0, note="risk_too_wide"))
            continue
        n = min(n, p.max_contracts)
        target = entry + side * p.target_R * risk_pts
        exit_px, how = None, None
        for j in range(entry_i, len(post)):
            b = post.iloc[j]
            hit_stop = (b["low"] <= stop) if side == 1 else (b["high"] >= stop)
            hit_tgt = (b["high"] >= target) if side == 1 else (b["low"] <= target)
            if hit_stop:
                gap_px = b["open"] if ((side == 1 and b["open"] < stop) or (side == -1 and b["open"] > stop)) else stop
                exit_px, how = gap_px - side * slip, "stop"
                break
            if hit_tgt:
                exit_px, how = target, "target"
                break
            if post.index[j].strftime("%H:%M") >= p.exit_time:
                exit_px, how = b["close"] - side * slip, "time"
                break
        if exit_px is None:
            exit_px, how = post["close"].iloc[-1] - side * slip, "eod"
        pnl = (exit_px - entry) * side * pv * n - comm * n
        trades.append(dict(date=day, side=side, entry=entry, stop=stop, target=target, exit=exit_px,
                           how=how, n=n, risk_pts=risk_pts, pnl=pnl, R=pnl / p.risk_usd, note=""))
    return pd.DataFrame(trades)


def stats(tr: pd.DataFrame, risk_usd: float) -> dict:
    if tr.empty or "side" not in tr:
        return {"trades": 0, "note": "沒有任何交易日,檢查資料"}
    t = tr[tr["side"] != 0]
    if t.empty:
        return dict(trades=0)
    wins, losses = t[t["pnl"] > 0], t[t["pnl"] <= 0]
    eq = tr["R"].cumsum() * risk_usd
    dd = (eq - eq.cummax()).min()
    pf = wins["pnl"].sum() / -losses["pnl"].sum() if len(losses) and losses["pnl"].sum() < 0 else np.inf
    return dict(days=len(tr), trades=len(t), trade_rate=round(len(t) / len(tr), 3),
                win_rate=round(len(wins) / len(t), 3),
                avg_win=round(wins["pnl"].mean(), 1) if len(wins) else 0,
                avg_loss=round(losses["pnl"].mean(), 1) if len(losses) else 0,
                payoff=round(wins["pnl"].mean() / -losses["pnl"].mean(), 2) if len(wins) and len(losses) else None,
                profit_factor=round(pf, 2), net=round(t["pnl"].sum(), 0),
                exp_R_per_trade=round(t["R"].mean(), 3), exp_R_per_day=round(tr["R"].mean(), 3),
                max_dd_usd=round(dd, 0), worst_day=round(t["pnl"].min(), 0), best_day=round(t["pnl"].max(), 0))


def scan(df, symbol, split=0.7):
    """參數掃描:前 70% 天數選參數、後 30% 驗證(避免只是挑到幸運的組合)。"""
    days = sorted(set(df.index.date))
    cut = days[int(len(days) * split)]
    ins, oos = df[df.index.date < cut], df[df.index.date >= cut]
    grid = dict(stop_mode=["mid", "opposite"], target_R=[1.0, 1.5, 2.0, 3.0],
                trend_filter=[True, False], max_or_atr=[0.25, 0.35, 0.6])
    rows = []
    for combo in itertools.product(*grid.values()):
        p = Params(**dict(zip(grid.keys(), combo)))
        si = stats(backtest(ins, symbol, p), p.risk_usd)
        so = stats(backtest(oos, symbol, p), p.risk_usd)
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
    df = synthetic() if a.synthetic else load_csv(a.csv)
    tag = a.tag or ("synthetic" if a.synthetic else f"{a.symbol}")
    os.makedirs(RESULTS, exist_ok=True)
    p = Params()
    tr = backtest(df, a.symbol, p)
    tr.to_csv(os.path.join(RESULTS, f"trades_{tag}.csv"), index=False)
    print(json.dumps(stats(tr, p.risk_usd), ensure_ascii=False, indent=1))
    if a.scan:
        res, cut = scan(df, a.symbol)
        res.to_csv(os.path.join(RESULTS, f"scan_{tag}.csv"), index=False)
        print("OOS 起始日:", cut)
        print(res.head(10).to_string())
