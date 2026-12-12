"""用「盤中權益路徑」模擬 Topstep 50K(考核 + XFA),可以正確套用盤中規則。

和 topstep_sim.py 的差別:那邊每天只有一個結果加一個「最差浮虧」;這裡每天有 97 個時間點(美東 08:00–16:00,
每 5 分鐘)的權益,所以可以模擬:
  - MLL 即時檢查(用每根 K 裡最差的浮虧)
  - 每日停損 S:當天權益跌到 −S 就全部平倉收工(用那根 K 收盤價成交,跳空時會比 S 多虧)
  - 每日停利 P:當天賺到 P 就平倉收工(考核期 P 不超過 $1,600,避免最佳單日超過目標 55%)
  - 達標就收工:考核累積到目標(且已交易 2 天)當下就平倉
  - 多市場組合:路徑直接相加
所有帳戶同時模擬(向量化),每天從歷史交易日隨機抽一天。
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class PathPolicy:
    risk: float = 500.0         # 1R 等於多少美元(口數依此換算)
    day_stop: float = 1e9       # 每日停損(美元),1e9 = 不設
    day_cap: float = 1600.0     # 每日停利(美元),考核期會再被一致性上限 1600 限制
    buffer: float = 100.0       # 每日停損最多只能用到離 MLL 還剩 buffer
    cushion_frac: float = 1e9   # 風險不超過 (餘額 − MLL) × cushion_frac,1e9 = 不縮
    min_room: float = 150.0     # 離 MLL 不到這麼多就當作失敗(實務上已經沒辦法交易)
    max_days: int = 90


def _day(c, w, bal, floor, risk, stop, cap):
    """N 個帳戶各走一天。c、w:N × T,單位 R。回傳 (當天損益, 是否碰到 MLL)。"""
    cd = c * risk[:, None]
    wd = w * risk[:, None]
    T = c.shape[1]
    breach = (bal[:, None] + wd) <= floor[:, None]
    hit_stop = cd <= -stop[:, None]
    hit_cap = cd >= cap[:, None]

    def first(mask):
        any_ = mask.any(axis=1)
        return np.where(any_, mask.argmax(axis=1), T)

    tb, ts, tc = first(breach), first(hit_stop), first(hit_cap)
    tex = np.minimum(ts, tc)
    failed = tb <= tex
    exit_idx = np.minimum(tex, T - 1)
    pnl = cd[np.arange(len(bal)), exit_idx]
    return pnl, failed & (tb < T)


def combine(paths_c, paths_w, pol: PathPolicy, n=4000, seed=0,
            target=3000.0, mll=2000.0, consistency=0.55, min_days=2):
    rng = np.random.default_rng(seed)
    D = len(paths_c)
    bal = np.zeros(n)
    peak = np.zeros(n)
    floor = np.full(n, -mll)
    best = np.zeros(n)
    days = np.zeros(n, dtype=int)
    state = np.zeros(n, dtype=int)  # 0 進行中, 1 通過, 2 失敗
    pass_day = np.full(n, -1)
    for d in range(pol.max_days):
        live = state == 0
        if not live.any():
            break
        idx = rng.integers(0, D, size=n)
        tgt = np.maximum(target, best / consistency)
        room = bal - floor
        state[live & (room < pol.min_room)] = 2
        live = state == 0
        risk = np.minimum(pol.risk, room * pol.cushion_frac)
        stop = np.minimum(pol.day_stop, np.maximum(room - pol.buffer, 1.0))
        cap = np.minimum(pol.day_cap, target * consistency - 50)
        need = tgt - bal
        cap = np.where(days + 1 >= min_days, np.minimum(cap, need), cap)
        pnl, failed = _day(paths_c[idx], paths_w[idx], bal, floor, risk, stop, cap)
        pnl = np.where(live, pnl, 0.0)
        failed &= live
        days += live
        state[failed] = 2
        ok = live & ~failed
        bal = np.where(ok, bal + pnl, bal)
        state[ok & (bal <= floor)] = 2
        best = np.where(ok, np.maximum(best, pnl), best)
        peak = np.maximum(peak, bal)
        floor = np.where(ok, np.minimum(peak - mll, 0.0), floor)
        tgt = np.maximum(target, best / consistency)
        passed = ok & (bal >= tgt) & (days >= min_days) & (state == 0)
        state[passed] = 1
        pass_day[passed] = days[passed]
    return dict(combine_pass=float(np.mean(state == 1)), combine_fail=float(np.mean(state == 2)),
                combine_timeout=float(np.mean(state == 0)),
                combine_days_median=float(np.median(pass_day[state == 1])) if (state == 1).any() else None)


def xfa(paths_c, paths_w, pol: PathPolicy, n=4000, seed=1, days_total=120, mll=2000.0,
        win_thr=150.0, win_need=5, pct_cap=0.5, abs_cap=2000.0, split=0.9, min_payout=125.0,
        payout_min_balance=2000.0, keep=1500.0):
    rng = np.random.default_rng(seed)
    D = len(paths_c)
    bal = np.zeros(n)
    peak = np.zeros(n)
    floor = np.full(n, -mll)
    paid = np.zeros(n, dtype=bool)
    windays = np.zeros(n, dtype=int)
    since = np.zeros(n)
    total = np.zeros(n)
    npay = np.zeros(n, dtype=int)
    dead = np.zeros(n, dtype=bool)
    for d in range(days_total):
        live = ~dead
        if not live.any():
            break
        idx = rng.integers(0, D, size=n)
        room = bal - floor
        dead |= live & (room < pol.min_room)
        live = ~dead
        risk = np.minimum(pol.risk, room * pol.cushion_frac)
        stop = np.minimum(pol.day_stop, np.maximum(room - pol.buffer, 1.0))
        cap = np.full(n, pol.day_cap)
        pnl, failed = _day(paths_c[idx], paths_w[idx], bal, floor, risk, stop, cap)
        failed &= live
        dead |= failed
        ok = live & ~failed
        pnl = np.where(ok, pnl, 0.0)
        bal += pnl
        since += pnl
        dead |= ok & (bal <= floor)
        windays += (ok & (pnl >= win_thr))
        peak = np.where(~paid, np.maximum(peak, bal), peak)
        floor = np.where(~paid, np.minimum(peak - mll, 0.0), floor)
        can = ok & ~dead & (windays >= win_need) & (since > 0) & (bal >= payout_min_balance)
        amt = np.minimum(np.minimum(pct_cap * bal, abs_cap), bal - keep)
        do = can & (amt >= min_payout)
        bal = np.where(do, bal - amt, bal)
        total += np.where(do, amt * split, 0.0)
        npay += do
        paid |= do
        floor = np.where(do, 0.0, floor)
        windays = np.where(do, 0, windays)
        since = np.where(do, 0.0, since)
    return dict(xfa_any_payout=float(np.mean(npay > 0)), xfa_blown=float(np.mean(dead)),
                xfa_net_payout_mean_6m=float(total.mean()))


def zero_edge(c, w):
    """扣掉平均每日漂移(按時間均勻扣),得到同樣波動但沒有優勢的路徑。"""
    mu = c[:, -1].mean()
    frac = np.linspace(0, 1, c.shape[1])[None, :]
    return c - mu * frac, w - mu * frac
