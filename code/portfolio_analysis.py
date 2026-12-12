"""把各策略的盤中路徑組合起來,用 path_sim 照 Topstep 規則比較。

用法:python3 portfolio_analysis.py <results 資料夾>
組合方式:同一個 Topstep 交易日(前一晚 18:00 ET 到當天 16:00 ET)內,先走隔夜路徑,再接上現貨時段路徑。
挑選規則:參數(風險、每日停損、縮倉)只用前 70% 的交易日挑,再拿後 30% 驗證,並和「零優勢」對照組比較。
"""
import itertools
import json
import os
import sys

import numpy as np
import pandas as pd

import path_sim as ps

RES = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(__file__), "..", "results")
RTH_FROM = 19  # 共同時間格第 19 格 = 09:35 ET(第一根現貨 K 收盤)


def load_rth(mkt, strat):
    z = np.load(os.path.join(RES, f"paths_{mkt}.npz"))
    k = strat.replace(" ", "_")
    ok = z[k + "__ok"]
    return pd.Series(range(int(ok.sum())), index=z["days"][ok]), z[k + "__close"][ok][:, RTH_FROM:], z[k + "__worst"][ok][:, RTH_FROM:]


def load_on(mkt, strat):
    z = np.load(os.path.join(RES, f"paths_ON_{mkt}.npz"))
    k = strat.replace(" ", "_")
    ok = z["ok"]
    return pd.Series(range(int(ok.sum())), index=z["days"][ok]), z[k + "__close"][ok], z[k + "__worst"][ok]


def combine_legs(legs):
    """legs:[(index Series, close, worst, weight, 'on'/'rth')]。只留所有腿都有資料的日子。
    隔夜腿排在前面,現貨腿排在後面;同一段時間的多條腿直接相加。"""
    common = sorted(set.intersection(*[set(l[0].index) for l in legs]))
    on = [l for l in legs if l[4] == "on"]
    rth = [l for l in legs if l[4] == "rth"]
    parts_c, parts_w, base = [], [], np.zeros(len(common))
    for group in (on, rth):
        if not group:
            continue
        c = sum(l[3] * l[1][l[0].loc[common].to_numpy()] for l in group)
        w = sum(l[3] * l[2][l[0].loc[common].to_numpy()] for l in group)
        parts_c.append(c + base[:, None])
        parts_w.append(w + base[:, None])
        base = base + c[:, -1]
    return np.array(common), np.hstack(parts_c), np.hstack(parts_w)


def stats(c):
    r = c[:, -1]
    return dict(days=len(r), R_per_day=round(float(r.mean()), 4),
                sharpe=round(float(r.mean() / r.std() * np.sqrt(252)), 2), win_days=round(float((r > 0).mean()), 3),
                worst_day=round(float(r.min()), 2))


def main():
    cands = {}
    nq_nb = load_rth("NQ", "NB m1.0 30min bound")
    es_nb = load_rth("ES", "NB m1.5 30min bound")
    nq_on = load_on("NQ", "ON long")
    cands["NQ 噪音邊界"] = [(*nq_nb, 1.0, "rth")]
    cands["NQ 隔夜做多"] = [(*nq_on, 1.0, "on")]
    cands["NQ 隔夜 + 噪音邊界"] = [(*nq_on, 1.0, "on"), (*nq_nb, 1.0, "rth")]
    cands["NQ 隔夜半量 + 噪音邊界"] = [(*nq_on, 0.5, "on"), (*nq_nb, 1.0, "rth")]
    cands["NQ + ES 噪音邊界"] = [(*nq_nb, 1.0, "rth"), (*es_nb, 0.7, "rth")]
    cands["NQ 隔夜 + NQ、ES 噪音邊界"] = [(*nq_on, 0.7, "on"), (*nq_nb, 1.0, "rth"), (*es_nb, 0.7, "rth")]
    for extra in ["YM", "CL"]:
        if os.path.exists(os.path.join(RES, f"paths_{extra}.npz")):
            cands[f"NQ 噪音邊界 + {extra} 噪音邊界"] = [(*nq_nb, 1.0, "rth"), (*load_rth(extra, "NB m1.0 30min bound"), 0.7, "rth")]

    on_d, on_c, _ = combine_legs([(*nq_on, 1.0, "on")])
    nb_d, nb_c, _ = combine_legs([(*nq_nb, 1.0, "rth")])
    both = sorted(set(on_d) & set(nb_d))
    corr = np.corrcoef(on_c[np.isin(on_d, both), -1], nb_c[np.isin(nb_d, both), -1])[0, 1]
    print("NQ 隔夜 與 噪音邊界 的每日相關係數", round(float(corr), 3))

    grid = list(itertools.product([300, 400, 500, 750, 1000], [1e9, 1.0, 1.5, 2.0], [1e9, 0.5, 0.35]))
    rows = []
    for name, legs in cands.items():
        days, c, w = combine_legs(legs)
        # 讓組合的每日標準差和單一策略一致,風險金額才可比較(1R = 組合每日標準差 / NQ 噪音邊界每日標準差)
        scale = nb_c[:, -1].std() / c[:, -1].std()
        c, w = c * scale, w * scale
        cut = int(len(days) * 0.7)
        st = dict(name=name, **stats(c), is_=stats(c[:cut]), oos=stats(c[cut:]))
        print(json.dumps(st, ensure_ascii=False))
        best, best_p = None, -1
        for risk, stopR, cf in grid:
            pol = ps.PathPolicy(risk=risk, day_stop=stopR * risk if stopR < 1e8 else 1e9, cushion_frac=cf)
            p = ps.combine(c[:cut], w[:cut], pol, n=3000, seed=11)["combine_pass"]
            if p > best_p:
                best, best_p = (risk, stopR, cf), p
        risk, stopR, cf = best
        pol = ps.PathPolicy(risk=risk, day_stop=stopR * risk if stopR < 1e8 else 1e9, cushion_frac=cf)
        # XFA:另外挑風險(同樣只用前 70%),每日停損沿用
        bx, bx_v = None, -1
        for rx in [200, 300, 400, 500, 750]:
            px = ps.PathPolicy(risk=rx, day_stop=stopR * rx if stopR < 1e8 else 1e9, cushion_frac=cf, day_cap=1e9)
            v = ps.xfa(c[:cut], w[:cut], px, n=3000, seed=12)["xfa_net_payout_mean_6m"]
            if v > bx_v:
                bx, bx_v = rx, v
        polx = ps.PathPolicy(risk=bx, day_stop=stopR * bx if stopR < 1e8 else 1e9, cushion_frac=cf, day_cap=1e9)
        zc, zw = ps.zero_edge(c, w)
        for lbl, cc, ww in [("is", c[:cut], w[:cut]), ("oos", c[cut:], w[cut:]), ("all", c, w), ("zero_edge", zc, zw)]:
            r1 = ps.combine(cc, ww, pol, n=6000, seed=21)
            r2 = ps.xfa(cc, ww, polx, n=6000, seed=22)
            rows.append(dict(name=name, sample=lbl, risk=risk, day_stop_R=stopR if stopR < 1e8 else None,
                             cushion_frac=cf if cf < 1e8 else None, risk_xfa=bx, **r1, **r2,
                             end_to_end=round(r1["combine_pass"] * r2["xfa_any_payout"], 3)))
            print(rows[-1])
    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(RES, "portfolio_mc.csv"), index=False)
    pd.set_option("display.width", 250)
    print(out[["name", "sample", "risk", "day_stop_R", "cushion_frac", "risk_xfa", "combine_pass", "combine_fail",
               "combine_timeout", "combine_days_median", "xfa_any_payout", "xfa_net_payout_mean_6m", "end_to_end"]].to_string())


if __name__ == "__main__":
    main()
