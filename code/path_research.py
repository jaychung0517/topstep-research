"""噪音邊界動能(NB)在多個市場的「盤中權益路徑」。

strategy_search.py 只輸出每天的結果;這裡另外存下每天每根 5 分 K 收盤時的累積損益(以 R 計),
以及那根 K 裡最差的浮動損益,讓 Topstep 模擬可以正確套用盤中規則:
  - 最大虧損(MLL)以即時權益檢查
  - 每日停損(當天累積虧到某金額就全部平倉收工)
  - 每日停利(當天賺到某金額就平倉,配合一致性規則)
  - 多市場組合(各市場路徑按美東時間對齊後相加)

輸出 results/paths_{MKT}.npz:days(YYYYMMDD 整數)、grid(美東分鐘)、以及每個策略的 close/worst 矩陣(天 × 時間格)。
"""
import os

import numpy as np
import pandas as pd

import backtest_orb as bo
import strategy_search as ss

DATA = os.path.join(os.path.dirname(__file__), "..", "data")

MARKETS = dict(ss.MARKETS)
MARKETS.update({
    "YM": dict(file="dow_5m.csv", contract="MYM", pv=0.5, tick=1.0, comm=1.22, start="09:30", end="16:00"),
    "RTY": dict(file="rty_5m.csv", contract="M2K", pv=5.0, tick=0.10, comm=1.22, start="09:30", end="16:00"),
    "CL": dict(file="wti_5m.csv", contract="MCL", pv=100.0, tick=0.01, comm=1.72, start="09:00", end="14:30"),
})

GRID = np.arange(8 * 60, 16 * 60 + 1, 5)  # 08:00–16:00 美東,每 5 分鐘一格(格子時間 = 那根 K 的收盤時間)


def nb_path(P, m, mult=1.0, every=6, stop="bound"):
    """與 ss.noise_boundary 相同的規則,但每根 K 都記錄權益。回傳 (close_eq, worst_eq),單位 R,形狀 天 × 根。
    權益 = 已實現 + 持倉以該價「立刻平倉」的價值(含一個 tick 滑價與手續費)。"""
    O, C, Op, H, L = P["O"], P["C"], P["Op"], P["H"], P["L"]
    prevC, sig, twap = P["prevC"], P["sigma"], P["twap"]
    nd, nb = C.shape
    slip = m["tick"]
    close_eq = np.full((nd, nb), np.nan)
    worst_eq = np.full((nd, nb), np.nan)
    is_check = np.zeros(nb, dtype=bool)
    is_check[list(range(every - 1, nb - 1, every))] = True
    for d in range(nd):
        if not np.isfinite(prevC[d]) or not np.all(np.isfinite(sig[d])):
            continue
        n = ss.contracts(O[d], P["day_move"][d], m)
        if n == 0:
            continue
        k_usd = m["pv"] * n / ss.RISK          # 每點值多少 R
        cost = (m["comm"] * n) / ss.RISK       # 每趟手續費(R)
        ub = max(O[d], prevC[d]) * (1 + mult * sig[d])
        lb = min(O[d], prevC[d]) * (1 - mult * sig[d])
        pos, entry, real = 0, 0.0, 0.0
        for j in range(nb):
            if pos:
                liq = lambda px: real + ((px - pos * slip) - entry) * pos * k_usd - cost
                close_eq[d, j] = liq(C[d, j])
                worst_eq[d, j] = min(liq(L[d, j] if pos == 1 else H[d, j]), close_eq[d, j])
            else:
                close_eq[d, j] = worst_eq[d, j] = real
            if not is_check[j]:
                continue
            px = C[d, j]
            if pos == 1:
                sl = max(ub[j], twap[d, j]) if stop == "vwap" else ub[j]
                if px < sl:
                    real += (Op[d, j + 1] - slip - entry) * k_usd - cost
                    pos = 0
            elif pos == -1:
                sl = min(lb[j], twap[d, j]) if stop == "vwap" else lb[j]
                if px > sl:
                    real += (entry - Op[d, j + 1] - slip) * k_usd - cost
                    pos = 0
            if pos == 0:
                if px > ub[j]:
                    pos, entry = 1, Op[d, j + 1] + slip
                elif px < lb[j]:
                    pos, entry = -1, Op[d, j + 1] - slip
    return close_eq, worst_eq


def to_grid(mat, start, nb):
    """把 天 × 根 的矩陣放到共同的美東時間格上:開盤前補 0,收盤後延用最後的權益。"""
    s = int(start[:2]) * 60 + int(start[3:])
    out = np.zeros((mat.shape[0], len(GRID)))
    bar_close = s + 5 * (np.arange(nb) + 1)
    idx = np.searchsorted(GRID, bar_close)
    out[:, idx] = mat
    last = idx[-1]
    out[:, last + 1:] = mat[:, [-1]]
    # 中間沒有對到的格子(不會發生,保險用)延用前值
    for g in range(idx[0] + 1, last + 1):
        if g not in set(idx):
            out[:, g] = out[:, g - 1]
    return out


def main():
    os.makedirs(bo.RESULTS, exist_ok=True)
    configs = [("NB m1.0 30min bound", dict(mult=1.0, every=6, stop="bound")),
               ("NB m1.5 30min bound", dict(mult=1.5, every=6, stop="bound")),
               ("NB m1.0 60min bound", dict(mult=1.0, every=12, stop="bound"))]
    summary = []
    for name, m in MARKETS.items():
        path = os.path.join(DATA, m["file"])
        if not os.path.exists(path):
            print(name, "沒有資料,略過")
            continue
        df = bo.load_csv(path)
        print(name, "價格範圍", round(float(df["close"].min()), 3), round(float(df["close"].max()), 3), "筆數", len(df))
        mats, nb = ss.session_matrix(df, m["start"], m["end"])
        P = ss.prepare(mats)
        days = np.array([int(pd.Timestamp(x).strftime("%Y%m%d")) for x in P["days"]])
        save = dict(days=days, grid=GRID)
        for label, kw in configs:
            ce, we = nb_path(P, m, **kw)
            ok = np.all(np.isfinite(ce), axis=1)
            key = label.replace(" ", "_")
            save[key + "__close"] = to_grid(np.where(ok[:, None], ce, 0.0), m["start"], nb).astype(np.float32)
            save[key + "__worst"] = to_grid(np.where(ok[:, None], we, 0.0), m["start"], nb).astype(np.float32)
            save[key + "__ok"] = ok
            R = ce[ok, -1]
            cut = int(len(R) * 0.7)
            sh = lambda x: round(float(np.mean(x) / np.std(x) * np.sqrt(252)), 2) if np.std(x) > 0 else 0.0
            summary.append(dict(market=name, strategy=label, days=int(ok.sum()),
                                R_per_day=round(float(R.mean()), 4), sharpe=sh(R),
                                is_R=round(float(R[:cut].mean()), 4), is_sharpe=sh(R[:cut]),
                                oos_R=round(float(R[cut:].mean()), 4), oos_sharpe=sh(R[cut:])))
            print(summary[-1])
            # 和 strategy_search 的結果核對(同一規則,最後一根的權益應等於當天結果)
            if label == "NB m1.0 30min bound":
                ref, _, _ = ss.noise_boundary(P, m, 1.0, 6, "bound")
                diff = np.nanmax(np.abs(ref[ok] - R))
                print(name, "與 strategy_search 的最大差異", float(diff))
        np.savez_compressed(os.path.join(bo.RESULTS, f"paths_{name}.npz"), **save)
    pd.DataFrame(summary).to_csv(os.path.join(bo.RESULTS, "paths_summary.csv"), index=False)


if __name__ == "__main__":
    main()
