"""
Topstep 50K 規則模擬器(Trading Combine + Express Funded Account)
-----------------------------------------------------------------
輸入:每日交易結果的抽樣器(以 R 倍數表示,1R = 當天計畫停損金額)。
     可用「參數化」(勝率、盈虧比)或「拔靴法」(從回測交易清單抽樣)。
輸出:考核通過率、平均天數、被 MLL 打爆的機率,以及 XFA 出金機率與金額。

規則依據:docs/01_Topstep規則整理.md(2026-12-12 查詢)
- Combine 50K:目標 $3,000、MLL $2,000(收盤餘額追蹤、追到起始餘額鎖住、盤中即時檢查)、
  一致性:最佳單日 > 目標 55% 時,目標提高為 最佳單日/0.55;最少 2 個交易日。
- XFA 50K:起始 $0、MLL -$2,000 追蹤到 $0 鎖住;第一次出金後 MLL = $0;
  Standard 出金:5 個獲利日(>= $150)+ 上次出金後淨利 > 0;上限 min(50% 餘額, $2,000);分潤 90%。
  Scaling:餘額 < $1,500 最多 2 口小型(20 口微型)。

用法:python3 topstep_sim.py   (跑參數敏感度表,寫到 ../results/)
"""
from __future__ import annotations
import json
import os
from dataclasses import dataclass, asdict, field
import numpy as np

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "results")


# ---------------------------------------------------------------- 規則參數
@dataclass
class CombineRules:
    profit_target: float = 3000.0
    mll: float = 2000.0
    consistency: float = 0.55
    min_days: int = 2


@dataclass
class XFARules:
    mll: float = 2000.0
    win_day_threshold: float = 150.0
    win_days_needed: int = 5
    payout_pct_cap: float = 0.50
    payout_abs_cap: float = 2000.0
    split: float = 0.90
    min_payout: float = 125.0


# ---------------------------------------------------------------- 交易政策
@dataclass
class Policy:
    risk_combine: float = 250.0      # 考核期每筆計畫停損金額
    risk_xfa: float = 200.0          # XFA 期每筆計畫停損金额
    min_risk: float = 60.0           # 低於這個金額就不值得交易(約 1 口 MNQ 的最小停損)
    buffer: float = 100.0            # 離 MLL 保留的安全距離
    shrink_near_target: bool = True  # 接近目標時縮小風險,剛好用一筆贏單過關
    target_R: float = 2.0            # 贏單大約幾 R(用來計算縮小後的風險)
    tail_R: float = 2.0              # 最壞的一天大約虧幾 R(離 MLL 至少要留這麼多 R)
    max_days_combine: int = 60       # 約 3 個月訂閱
    max_days_xfa: int = 120          # 約 6 個月
    payout_min_balance: float = 2000.0   # 餘額至少多少才申請出金(讓 MLL 先鎖在 0)
    payout_keep: float = 1500.0          # 出金後至少留多少緩衝在帳戶


# ---------------------------------------------------------------- 每日結果抽樣器
class ParamSampler:
    """參數化:每天有 trade_prob 機率出手一次;贏 +win_R、輸 -1R(含滑價 loss_extra_R),
    另有 tail_prob 機率出現跳空/急殺,虧損放大到 tail_R。成本以每筆 cost_R 扣除。"""

    def __init__(self, win_rate, win_R, trade_prob=0.9, cost_R=0.05,
                 loss_extra_R=0.05, tail_prob=0.01, tail_R=2.0, seed=None):
        self.p, self.w, self.tp = win_rate, win_R, trade_prob
        self.cost, self.lx, self.tailp, self.tailR = cost_R, loss_extra_R, tail_prob, tail_R
        self.rng = np.random.default_rng(seed)

    def draw(self, n):
        r = np.zeros(n)
        u = self.rng.random(n)
        trade = self.rng.random(n) < self.tp
        win = u < self.p
        r[win] = self.w
        r[~win] = -(1.0 + self.lx)
        tail = (~win) & (self.rng.random(n) < self.tailp)
        r[tail] = -self.tailR
        r = r - self.cost
        r[~trade] = 0.0
        return r


class BootstrapSampler:
    """拔靴法:從真實每日 R 序列(含不出手的 0)抽樣。
    若再給 intraday_worst_R(當天盤中最差的未實現 R),模擬時會用它檢查即時 MLL。"""

    def __init__(self, daily_R, seed=None, intraday_worst_R=None):
        self.data = np.asarray(daily_R, dtype=float)
        self.worst = None if intraday_worst_R is None else np.minimum(np.asarray(intraday_worst_R, dtype=float), self.data)
        self.rng = np.random.default_rng(seed)

    def draw(self, n):
        i = self.rng.integers(0, len(self.data), size=n)
        if self.worst is None:
            return self.data[i]
        return np.column_stack([self.data[i], self.worst[i]])


def _split(r):
    """每日抽樣結果:收盤 R、盤中最差 R。"""
    if np.ndim(r) == 0:
        return float(r), min(float(r), 0.0)
    return float(r[0]), min(float(r[1]), float(r[0]), 0.0)


# ---------------------------------------------------------------- 單次模擬
def run_combine(sampler, rules: CombineRules, pol: Policy):
    bal, peak = 0.0, 0.0
    floor = -rules.mll
    best = 0.0
    days = 0
    rs = sampler.draw(pol.max_days_combine)
    for d in range(pol.max_days_combine):
        target = max(rules.profit_target, best / rules.consistency)
        room = bal - floor - pol.buffer
        risk = pol.risk_combine
        if pol.shrink_near_target:
            need = target - bal
            risk = min(risk, max(need / pol.target_R, pol.min_risk))
        # 一致性:讓單日最大獲利不超過 55% 上限
        risk = min(risk, (rules.profit_target * rules.consistency - 50) / max(pol.target_R, 1e-9))
        # 最壞情況(tail)也不能碰到 MLL
        risk = min(risk, room / pol.tail_R)
        if risk < pol.min_risk:
            return dict(result="stuck", days=days, bal=bal)
        r, worst = _split(rs[d])
        pnl = r * risk
        days += 1
        if bal + worst * risk <= floor:
            return dict(result="fail", days=days, bal=floor)
        bal += pnl
        if bal <= floor:
            return dict(result="fail", days=days, bal=bal)
        best = max(best, pnl)
        peak = max(peak, bal)
        floor = min(peak - rules.mll, 0.0)
        target = max(rules.profit_target, best / rules.consistency)
        if bal >= target and days >= rules.min_days:
            return dict(result="pass", days=days, bal=bal)
    return dict(result="timeout", days=days, bal=bal)


def run_xfa(sampler, rules: XFARules, pol: Policy):
    bal, peak = 0.0, 0.0
    floor = -rules.mll
    paid_out = False
    win_days = 0
    since_last = 0.0
    payouts = []
    first_payout_day = None
    rs = sampler.draw(pol.max_days_xfa)
    for d in range(pol.max_days_xfa):
        room = bal - floor - pol.buffer
        risk = min(pol.risk_xfa, room / pol.tail_R)
        if risk < pol.min_risk:
            return dict(result="stuck", days=d, payouts=payouts, first=first_payout_day)
        r, worst = _split(rs[d])
        pnl = r * risk
        if bal + worst * risk <= floor:
            return dict(result="blown", days=d + 1, payouts=payouts, first=first_payout_day)
        bal += pnl
        since_last += pnl
        if bal <= floor:
            return dict(result="blown", days=d + 1, payouts=payouts, first=first_payout_day)
        if pnl >= rules.win_day_threshold:
            win_days += 1
        if not paid_out:
            peak = max(peak, bal)
            floor = min(peak - rules.mll, 0.0)
        # 出金
        if (win_days >= rules.win_days_needed and since_last > 0
                and bal >= pol.payout_min_balance):
            amt = min(rules.payout_pct_cap * bal, rules.payout_abs_cap, bal - pol.payout_keep)
            if amt >= rules.min_payout:
                bal -= amt
                payouts.append(amt * rules.split)
                if first_payout_day is None:
                    first_payout_day = d + 1
                paid_out = True
                floor = 0.0
                win_days = 0
                since_last = 0.0
    return dict(result="alive", days=pol.max_days_xfa, payouts=payouts, first=first_payout_day)


# ---------------------------------------------------------------- 蒙地卡羅
def monte_carlo(sampler, n=5000, pol: Policy | None = None,
                crules: CombineRules | None = None, xrules: XFARules | None = None):
    pol = pol or Policy()
    crules = crules or CombineRules()
    xrules = xrules or XFARules()
    c = [run_combine(sampler, crules, pol) for _ in range(n)]
    x = [run_xfa(sampler, xrules, pol) for _ in range(n)]
    res = {}
    cr = np.array([o["result"] for o in c])
    cd = np.array([o["days"] for o in c])
    res["combine_pass"] = float(np.mean(cr == "pass"))
    res["combine_fail"] = float(np.mean((cr == "fail") | (cr == "stuck")))
    res["combine_timeout"] = float(np.mean(cr == "timeout"))
    res["combine_days_median"] = float(np.median(cd[cr == "pass"])) if (cr == "pass").any() else None
    xr = np.array([o["result"] for o in x])
    npay = np.array([len(o["payouts"]) for o in x])
    tot = np.array([sum(o["payouts"]) for o in x])
    first = np.array([o["first"] for o in x if o["first"] is not None])
    res["xfa_any_payout"] = float(np.mean(npay > 0))
    res["xfa_blown"] = float(np.mean((xr == "blown") | (xr == "stuck")))
    res["xfa_blown_before_payout"] = float(np.mean(((xr == "blown") | (xr == "stuck")) & (npay == 0)))
    res["xfa_first_payout_days_median"] = float(np.median(first)) if len(first) else None
    res["xfa_net_payout_mean_6m"] = float(tot.mean())
    # 從買考核到第一次出金:考核每次失敗要 Reset 重來(Standard $49 月費 / $49 Reset + $149 啟用)
    p = res["combine_pass"]
    res["expected_combine_attempts"] = (1 / p) if p > 0 else None
    res["end_to_end_payout_prob_single_try"] = p * res["xfa_any_payout"]
    return res


def sensitivity(n=3000):
    rows = []
    for wr in [0.35, 0.40, 0.45, 0.50, 0.55, 0.60]:
        for wR in [1.0, 1.5, 2.0, 2.5]:
            s = ParamSampler(wr, wR, seed=42)
            pol = Policy(target_R=wR)
            r = monte_carlo(s, n=n, pol=pol)
            exp_R = 0.9 * (wr * wR - (1 - wr) * 1.05) - 0.05 * 0.9
            rows.append(dict(win_rate=wr, win_R=wR, exp_R_per_day=round(exp_R, 3), **r))
            print(wr, wR, round(exp_R, 3), round(r["combine_pass"], 3), round(r["xfa_any_payout"], 3))
    os.makedirs(RESULTS_DIR, exist_ok=True)
    with open(os.path.join(RESULTS_DIR, "sensitivity_grid.json"), "w") as f:
        json.dump(rows, f, ensure_ascii=False, indent=1)
    return rows


if __name__ == "__main__":
    sensitivity()
