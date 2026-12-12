"""擴大搜尋:兩種已發表的盤中動能策略,在那斯達克(MNQ)、標普(MES)、黃金(MGC)上回測,再跑 Topstep 模擬。

1. 噪音邊界動能 (Zarattini, Aziz, Barbon 2024, "Beat the Market"):
   用過去 14 天「同一時刻離開盤價的平均幅度」畫出上下邊界,每 30 分鐘檢查一次,
   突破上緣做多、跌破下緣做空;出場線是邊界與當日均價(這裡資料沒有成交量,用時間均價代替)的較緊者;收盤前平倉。
2. 最後半小時動能 (Gao, Han, Li, Zhou 2018):
   開盤後第一個半小時(含跳空)的方向,決定最後半小時做多或做空。

部位大小:每天用過去 14 天「開盤到收盤平均幅度」換算口數(研究時允許小數口),讓一個平均日波動約等於 1R(預設 $200)。
所有結果扣手續費與每邊 1 tick 滑價。前 70% 天數選參數、後 30% 驗證。
輸出 results/search_summary.csv、results/search_yearly.csv、results/search_mc.json
"""
import itertools
import re
import json
import os

import numpy as np
import pandas as pd

import backtest_orb as bo
import topstep_sim as ts

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "data")

MARKETS = {
    # 檔名, 合約, 每點價值, tick, 來回手續費, 交易時段(美東)
    "NQ": dict(file="NDX_5m.csv", contract="MNQ", pv=2.0, tick=0.25, comm=1.22, start="09:30", end="16:00"),
    "ES": dict(file="spx_5m.csv", contract="MES", pv=5.0, tick=0.25, comm=1.22, start="09:30", end="16:00"),
    "GC": dict(file="gold_5m.csv", contract="MGC", pv=10.0, tick=0.10, comm=1.24, start="08:20", end="13:30"),
}
RISK = 200.0
MAX_CONTRACTS = 50


def session_matrix(df, start, end):
    """把 5 分 K 整理成 天 × 根 的矩陣,只留完整的交易日。"""
    tod = df.index.strftime("%H:%M")
    s = df[(tod >= start) & (tod < end)].copy()
    s["day"] = s.index.date
    s["k"] = ((s.index.hour * 60 + s.index.minute) - (int(start[:2]) * 60 + int(start[3:]))) // 5
    nbar = ((int(end[:2]) * 60 + int(end[3:])) - (int(start[:2]) * 60 + int(start[3:]))) // 5
    mats = {c: s.pivot_table(index="day", columns="k", values=c) for c in ["open", "high", "low", "close"]}
    full = mats["close"].notna().sum(axis=1) == nbar
    mats = {c: m.loc[full].reindex(columns=range(nbar)) for c, m in mats.items()}
    return mats, nbar


def prepare(mats):
    O = mats["open"][0].to_numpy()
    C = mats["close"].to_numpy()
    H, L, Op = mats["high"].to_numpy(), mats["low"].to_numpy(), mats["open"].to_numpy()
    days = np.array(mats["close"].index)
    prevC = np.r_[np.nan, C[:-1, -1]]
    # 若前一個完整交易日不是緊鄰的上一天(中間缺資料),不用它的收盤
    gap_days = np.r_[999, np.diff(pd.to_datetime(days)).astype("timedelta64[D]").astype(int)]
    prevC[gap_days > 4] = np.nan
    move = np.abs(C / O[:, None] - 1)
    sigma = pd.DataFrame(move).rolling(14, min_periods=10).mean().shift(1).to_numpy()
    day_move = pd.Series(np.abs(C[:, -1] / O - 1)).rolling(14, min_periods=10).mean().shift(1).to_numpy()
    typ = (H + L + C) / 3
    twap = np.cumsum(typ, axis=1) / np.arange(1, C.shape[1] + 1)
    return dict(O=O, C=C, H=H, L=L, Op=Op, days=days, prevC=prevC, sigma=sigma, day_move=day_move, twap=twap)


def contracts(O, day_move, m):
    """用小數口數計算(研究用),讓每一天都按同樣的波動風險入場;實盤時口數 = 風險金額換算後取整,
    風險金額開到 $500 以上時,取整造成的誤差就不大。"""
    if not np.isfinite(day_move) or day_move <= 0:
        return 0
    return RISK / (O * day_move * m["pv"])


def noise_boundary(P, m, mult=1.0, every=6, stop="vwap"):
    """every=6 代表每 6 根 5 分 K(30 分鐘)檢查一次。"""
    O, C, Op, prevC, sig, twap = P["O"], P["C"], P["Op"], P["prevC"], P["sigma"], P["twap"]
    nd, nb = C.shape
    slip = m["tick"]
    out = np.full(nd, np.nan)
    worst = np.full(nd, np.nan)
    ntr = np.zeros(nd, dtype=int)
    checks = list(range(every - 1, nb - 1, every))
    H, L = P["H"], P["L"]
    for d in range(nd):
        if not np.isfinite(prevC[d]) or not np.all(np.isfinite(sig[d])):
            continue
        n = contracts(O[d], P["day_move"][d], m)
        if n == 0:
            continue
        ub = max(O[d], prevC[d]) * (1 + mult * sig[d])
        lb = min(O[d], prevC[d]) * (1 - mult * sig[d])
        pos, entry, pnl, trades = 0, 0.0, 0.0, 0
        low_mark, kin = 0.0, 0
        for k in checks:
            if pos:  # 持倉期間每根 K 的最差未實現損益(停損要等到下一個檢查點才執行)
                adverse = (L[d, kin:k + 1].min() - entry) if pos == 1 else (entry - H[d, kin:k + 1].max())
                low_mark = min(low_mark, pnl + adverse * m["pv"] * n - m["comm"] * n)
                kin = k + 1
            px = C[d, k]
            if pos == 1:
                sl = max(ub[k], twap[d, k]) if stop == "vwap" else ub[k]
                if px < sl:
                    ex = Op[d, k + 1] - slip
                    pnl += (ex - entry) * m["pv"] * n - m["comm"] * n
                    pos = 0
            elif pos == -1:
                sl = min(lb[k], twap[d, k]) if stop == "vwap" else lb[k]
                if px > sl:
                    ex = Op[d, k + 1] + slip
                    pnl += (entry - ex) * m["pv"] * n - m["comm"] * n
                    pos = 0
            if pos == 0:
                if px > ub[k]:
                    pos, entry, trades, kin = 1, Op[d, k + 1] + slip, trades + 1, k + 1
                elif px < lb[k]:
                    pos, entry, trades, kin = -1, Op[d, k + 1] - slip, trades + 1, k + 1
        if pos:
            adverse = (L[d, kin:].min() - entry) if pos == 1 else (entry - H[d, kin:].max())
            low_mark = min(low_mark, pnl + adverse * m["pv"] * n - m["comm"] * n)
            ex = C[d, -1] - pos * slip
            pnl += (ex - entry) * pos * m["pv"] * n - m["comm"] * n
        out[d] = pnl / RISK
        worst[d] = min(low_mark, pnl) / RISK
        ntr[d] = trades
    return out, ntr, worst


def noise_boundary_hs(P, m, mult=1.0, every=6, stop="bound", hs=None):
    """同 noise_boundary,但多一張「保護停損單」:進場後在 進場價 ∓ hs × 1R 的價距 掛停損(盤中隨時觸發)。
    hs=None 時結果應與 noise_boundary 完全相同(用來驗證)。"""
    O, C, Op, prevC, sig, twap = P["O"], P["C"], P["Op"], P["prevC"], P["sigma"], P["twap"]
    H, L = P["H"], P["L"]
    nd, nb = C.shape
    slip = m["tick"]
    out = np.full(nd, np.nan)
    worst = np.full(nd, np.nan)
    ntr = np.zeros(nd, dtype=int)
    is_check = np.zeros(nb, dtype=bool)
    is_check[list(range(every - 1, nb - 1, every))] = True
    for d in range(nd):
        if not np.isfinite(prevC[d]) or not np.all(np.isfinite(sig[d])):
            continue
        n = contracts(O[d], P["day_move"][d], m)
        if n == 0:
            continue
        rdist = O[d] * P["day_move"][d]
        ub = max(O[d], prevC[d]) * (1 + mult * sig[d])
        lb = min(O[d], prevC[d]) * (1 - mult * sig[d])
        pos, entry, pnl, trades, low_mark, sp = 0, 0.0, 0.0, 0, 0.0, None
        for j in range(nb):
            if pos:
                if sp is not None and ((pos == 1 and L[d, j] <= sp) or (pos == -1 and H[d, j] >= sp)):
                    ex = (min(Op[d, j], sp) - slip) if pos == 1 else (max(Op[d, j], sp) + slip)
                    pnl += (ex - entry) * pos * m["pv"] * n - m["comm"] * n
                    low_mark = min(low_mark, pnl)
                    pos, sp = 0, None
                else:
                    adverse = (L[d, j] - entry) if pos == 1 else (entry - H[d, j])
                    low_mark = min(low_mark, pnl + adverse * m["pv"] * n - m["comm"] * n)
            if not is_check[j]:
                continue
            px = C[d, j]
            if pos == 1:
                sl = max(ub[j], twap[d, j]) if stop == "vwap" else ub[j]
                if px < sl:
                    pnl += (Op[d, j + 1] - slip - entry) * m["pv"] * n - m["comm"] * n
                    pos, sp = 0, None
            elif pos == -1:
                sl = min(lb[j], twap[d, j]) if stop == "vwap" else lb[j]
                if px > sl:
                    pnl += (entry - Op[d, j + 1] - slip) * m["pv"] * n - m["comm"] * n
                    pos, sp = 0, None
            if pos == 0:
                if px > ub[j]:
                    pos, entry, trades = 1, Op[d, j + 1] + slip, trades + 1
                elif px < lb[j]:
                    pos, entry, trades = -1, Op[d, j + 1] - slip, trades + 1
                if pos and hs is not None:
                    sp = entry - pos * hs * rdist
        if pos:
            pnl += (C[d, -1] - pos * slip - entry) * pos * m["pv"] * n - m["comm"] * n
        out[d] = pnl / RISK
        worst[d] = min(low_mark, pnl) / RISK
        ntr[d] = trades
    return out, ntr, worst


def noise_boundary_simple(P, m, mult=1.0, entry_end_k=29, stop="ref"):
    """好執行的版本:只在前段時間找第一次突破(每 30 分鐘看一次),進場後掛一張固定停損單,收盤前平倉。
    entry_end_k: 最後一次可進場的檢查點(第幾根 5 分 K 收盤),29 = 12:00。
    stop: ref = 參考價(今天開盤與昨收較靠近另一邊的那個,也就是噪音區的起點);
          opp = 對面的邊界;half = 進場點與參考價的中間。"""
    O, C, Op, prevC, sig = P["O"], P["C"], P["Op"], P["prevC"], P["sigma"]
    H, L = P["H"], P["L"]
    nd, nb = C.shape
    slip = m["tick"]
    out = np.full(nd, np.nan)
    worst = np.full(nd, np.nan)
    ntr = np.zeros(nd, dtype=int)
    checks = [k for k in range(5, nb - 1, 6) if k <= entry_end_k]
    for d in range(nd):
        if not np.isfinite(prevC[d]) or not np.all(np.isfinite(sig[d])):
            continue
        n = contracts(O[d], P["day_move"][d], m)
        if n == 0:
            continue
        ub = max(O[d], prevC[d]) * (1 + mult * sig[d])
        lb = min(O[d], prevC[d]) * (1 - mult * sig[d])
        side, ke = 0, None
        for k in checks:
            if C[d, k] > ub[k]:
                side, ke = 1, k + 1
                break
            if C[d, k] < lb[k]:
                side, ke = -1, k + 1
                break
        if not side:
            out[d], worst[d] = 0.0, 0.0
            continue
        entry = Op[d, ke] + side * slip
        ref = max(O[d], prevC[d]) if side == 1 else min(O[d], prevC[d])
        if stop == "ref":
            sl = ref
        elif stop == "opp":
            sl = lb[ke - 1] if side == 1 else ub[ke - 1]
        else:
            sl = (entry + ref) / 2
        if (entry - sl) * side <= 4 * m["tick"]:
            out[d], worst[d] = 0.0, 0.0
            continue
        ex, adverse = None, 0.0
        for j in range(ke, nb):
            if side == 1:
                adverse = min(adverse, L[d, j] - entry)
                if L[d, j] <= sl:
                    ex = min(Op[d, j], sl) - slip
                    break
            else:
                adverse = min(adverse, entry - H[d, j])
                if H[d, j] >= sl:
                    ex = max(Op[d, j], sl) + slip
                    break
        if ex is None:
            ex = C[d, -1] - side * slip
        pnl = (ex - entry) * side * m["pv"] * n - m["comm"] * n
        out[d] = pnl / RISK
        worst[d] = min(pnl, adverse * m["pv"] * n - m["comm"] * n) / RISK
        ntr[d] = 1
    return out, ntr, worst


def last_half_hour(P, m, confirm=False):
    O, C, Op, prevC = P["O"], P["C"], P["Op"], P["prevC"]
    nd, nb = C.shape
    slip = m["tick"]
    out = np.full(nd, np.nan)
    worst = np.full(nd, np.nan)
    ntr = np.zeros(nd, dtype=int)
    H, L = P["H"], P["L"]
    k_first, k_in = 5, nb - 6          # 第一個半小時結束那根;最後半小時第一根
    for d in range(nd):
        if not np.isfinite(prevC[d]):
            continue
        n = contracts(O[d], P["day_move"][d], m)
        if n == 0:
            continue
        r1 = C[d, k_first] / prevC[d] - 1
        side = 1 if r1 > 0 else -1
        if confirm:
            r_prev = C[d, k_in - 1] / C[d, k_in - 7] - 1
            if np.sign(r_prev) != side:
                out[d] = 0.0
                worst[d] = 0.0
                continue
        entry = Op[d, k_in] + side * slip
        ex = C[d, -1] - side * slip
        out[d] = ((ex - entry) * side * m["pv"] * n - m["comm"] * n) / RISK
        adverse = (L[d, k_in:].min() - entry) if side == 1 else (entry - H[d, k_in:].max())
        worst[d] = min(out[d], (adverse * m["pv"] * n - m["comm"] * n) / RISK)
        ntr[d] = 1
    return out, ntr, worst


def summarize(R, ntr, days, cut, W):
    ok = np.isfinite(R)
    R, ntr, days, W = R[ok], ntr[ok], days[ok], W[ok]
    ins, oos = days < cut, days >= cut

    def s(mask):
        r = R[mask]
        if len(r) == 0:
            return {}
        eq = np.cumsum(r) * RISK
        dd = float((eq - np.maximum.accumulate(eq)).min())
        return dict(days=int(len(r)), trades=int(ntr[mask].sum()), R_per_day=round(float(r.mean()), 4),
                    sharpe=round(float(r.mean() / r.std() * np.sqrt(252)) if r.std() > 0 else 0.0, 2),
                    win_days=round(float((r > 0).mean()), 3), max_dd_usd=round(dd, 0),
                    worst_day_R=round(float(r.min()), 2), best_day_R=round(float(r.max()), 2),
                    worst_intraday_R=round(float(W[mask].min()), 2))
    return s(ins), s(oos), s(np.ones(len(R), bool)), R, days, W


def main():
    os.makedirs(bo.RESULTS, exist_ok=True)
    rows, yearly, keep = [], [], {}
    for name, m in MARKETS.items():
        path = os.path.join(DATA, m["file"])
        if not os.path.exists(path):
            print(name, "沒有資料,略過")
            continue
        df = bo.load_csv(path)
        mats, nb = session_matrix(df, m["start"], m["end"])
        P = prepare(mats)
        days = P["days"]
        cut = days[int(len(days) * 0.7)]
        print(f"{name}: {len(days)} 個完整交易日,{days[0]} 到 {days[-1]},驗證段從 {cut} 開始,價格 {P['C'].min():.1f}–{P['C'].max():.1f}")
        configs = []
        for mult, every, stop in itertools.product([1.0, 1.5], [6, 12], ["vwap", "bound"]):
            configs.append((f"NB m{mult} {every * 5}min {stop}", lambda P, m, a=(mult, every, stop): noise_boundary(P, m, *a)))
        for hs in [1.5, 2.0, 2.5]:
            configs.append((f"NB m1.0 30min bound hs{hs}",
                            lambda P, m, a=hs: noise_boundary_hs(P, m, 1.0, 6, "bound", a)))
        configs.append(("LH30 all", lambda P, m: last_half_hour(P, m, False)))
        configs.append(("LH30 confirm", lambda P, m: last_half_hour(P, m, True)))
        for label, fn in configs:
            R, ntr, W = fn(P, m)
            si, so, sa, Rk, dk, Wk = summarize(R, ntr, days, cut, W)
            rows.append(dict(market=name, strategy=label, **{f"is_{k}": v for k, v in si.items()},
                             **{f"oos_{k}": v for k, v in so.items()}, **{f"all_{k}": v for k, v in sa.items()}))
            keep[(name, label)] = (Rk, dk, Wk)
            yr = pd.Series(Rk, index=pd.to_datetime(dk)).groupby(lambda t: t.year).mean().round(3)
            yearly.append(dict(market=name, strategy=label, **{str(k): v for k, v in yr.items()}))
    res = pd.DataFrame(rows)
    pd.DataFrame({**{f"{k[0]}|{k[1]}": pd.Series(v[0], index=pd.to_datetime(v[1])) for k, v in keep.items()},
                  **{f"{k[0]}|{k[1]}|worst": pd.Series(v[2], index=pd.to_datetime(v[1])) for k, v in keep.items()}}).to_csv(
        os.path.join(bo.RESULTS, "search_daily_R.csv"))
    res.to_csv(os.path.join(bo.RESULTS, "search_summary.csv"), index=False)
    pd.DataFrame(yearly).to_csv(os.path.join(bo.RESULTS, "search_yearly.csv"), index=False)
    pd.set_option("display.width", 250)
    cols = ["market", "strategy", "is_R_per_day", "is_sharpe", "oos_R_per_day", "oos_sharpe", "oos_max_dd_usd",
            "all_trades", "all_R_per_day", "all_sharpe", "all_max_dd_usd"]
    print(res[cols].to_string())
    print(pd.DataFrame(yearly).to_string())

    # 每個市場挑「前 70% 最好」的設定,看它在後 30% 與 Topstep 模擬的表現(不是挑後段最好的,避免作弊)
    mc = {}
    targets = [(nm, res[res["market"] == nm].sort_values("is_R_per_day", ascending=False).iloc[0]["strategy"])
               for nm in res["market"].unique()]
    for item in filter(None, os.environ.get("FORCE_MC", "").split(";")):
        nm, st = item.split("|")
        if (nm, st) in keep and (nm, st) not in targets:
            targets.append((nm, st))
    for name, best in targets:
        Rk, dk, Wk = keep[(name, best)]
        cut = dk[int(len(dk) * 0.7)]
        oosR, oosW = Rk[dk >= cut], Wk[dk >= cut]
        out = {"strategy": best}
        out["daily_R_std"] = round(float(np.std(Rk)), 3)
        out["R_q005_q98"] = [round(float(np.quantile(Rk, 0.005)), 2), round(float(np.quantile(Rk, 0.98)), 2)]
        out["intraday_worst_q005"] = round(float(np.quantile(Wk, 0.005)), 2)
        print(name, best, "每日 R 標準差", out["daily_R_std"], "0.5% 與 98% 分位", out["R_q005_q98"])
        scan_rows = []
        mu = float(np.mean(Rk))
        for lbl, data, wdata in [("all", Rk, Wk), ("oos", oosR, oosW), ("zero_edge", Rk - mu, Wk - mu)]:
            for rc, rx in itertools.product([300, 500, 750, 1000, 1500], [300, 500, 750]):
                pol = ts.Policy(risk_combine=rc, risk_xfa=rx, target_R=max(1.0, float(np.quantile(Rk, 0.98))),
                                tail_R=max(1.0, float(-np.quantile(Wk, 0.005))), max_days_combine=90)
                r = ts.monte_carlo(ts.BootstrapSampler(data, seed=3, intraday_worst_R=wdata), n=2000, pol=pol)
                r = {k: (None if v is None else round(float(v), 3)) for k, v in r.items()}
                out[f"{lbl}_risk{rc}_{rx}"] = r
                scan_rows.append(dict(market=name, strategy=best, sample=lbl, risk_combine=rc, risk_xfa=rx, **r))
        sr = pd.DataFrame(scan_rows)
        sr.to_csv(os.path.join(bo.RESULTS, f"search_risk_scan_{name}_{re.sub(r'[^A-Za-z0-9.]+', '_', best)}.csv"), index=False)
        print(sr[["sample", "risk_combine", "risk_xfa", "combine_pass", "combine_fail", "combine_timeout",
                  "combine_days_median", "xfa_any_payout", "xfa_blown_before_payout",
                  "end_to_end_payout_prob_single_try"]].to_string())
        mc[f"{name}|{best}"] = out
        print(name, best, json.dumps({k: (v.get("combine_pass"), v.get("xfa_any_payout"), v.get("end_to_end_payout_prob_single_try"))
                                      if isinstance(v, dict) else v for k, v in out.items()}, ensure_ascii=False))
    with open(os.path.join(bo.RESULTS, "search_mc.json"), "w") as f:
        json.dump(mc, f, ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
